"""llama.cpp provider: a supervised `llama-server.exe` subprocess.

Why a subprocess instead of a Python binding: `llama-cpp-python` ships source
only on PyPI, so using it on Windows means installing MSVC. The official
prebuilt binaries need nothing, and give us a Vulkan build for AMD GPUs out of
the box. Owning the process also means we control its lifetime — the model stays
resident between requests, which is the main latency win over a cold start.

The subprocess log is captured, not discarded. llama.cpp prints which device it
offloaded to, and that evidence is what `backend_info()` reports, so a
benchmark can never mistake a CPU run for a GPU run.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from typing import Any

import httpx

from .. import backend as backend_mod
from ..config import SETTINGS, llama_server_exe
from ..registry import ResolvedModel, resolve
from .base import ChatMessage, GenerationParams, Provider, ProviderError, StreamChunk

# How much subprocess output to retain for context in error messages.
_LOG_LINES = 400

# Offload evidence is captured separately: it is emitted once at startup, so a
# rolling tail would eventually evict exactly the lines that prove which device
# is serving. This deque is generously sized but still bounded.
_EVIDENCE_LINES = 200

# Substrings in llama.cpp's startup log that evidence GPU offload.
_OFFLOAD_MARKERS = (
    "offloaded",
    "vulkan",
    "cuda",
    "hip",
    "buffer size",
)


def _find_free_port(preferred: int | None = None) -> int:
    """Pick a free TCP port, preferring `preferred` when it is available."""
    if preferred:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", preferred))
                return preferred
            except OSError:
                pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _log_stream(handle, lines: deque[str], evidence: deque[str]) -> None:
    """Drain a pipe into bounded deques so the child never blocks on a full pipe."""
    try:
        for line in handle:
            text = line.rstrip()
            lines.append(text)
            if any(marker in text.lower() for marker in _OFFLOAD_MARKERS):
                evidence.append(text)
    except (ValueError, OSError):
        # Pipe closed during shutdown; nothing further to record.
        pass


class LlamaCppProvider(Provider):
    """A single llama.cpp server hosting one GGUF model."""

    name = "kasalix-llamacpp"

    def __init__(
        self,
        model: str,
        context_size: int | None = None,
        gpu_layers: int | None = None,
        threads: int | None = None,
        port: int | None = None,
        boot_timeout_s: float | None = None,
        verbosity: int = 4,
    ) -> None:
        super().__init__(model)
        self._resolved: ResolvedModel | None = None
        self._process: subprocess.Popen | None = None
        self._log: deque[str] = deque(maxlen=_LOG_LINES)
        self._evidence: deque[str] = deque(maxlen=_EVIDENCE_LINES)
        self._reader: threading.Thread | None = None
        self._port: int = port or 0
        self._load_started_at: float | None = None
        self._load_ms: float | None = None

        self._backend = backend_mod.detect(gpu_layers=SETTINGS.gpu_layers if gpu_layers is None else gpu_layers)
        self._context_size = context_size or SETTINGS.context_size
        self._gpu_layers = self._backend.gpu_layers if gpu_layers is None else gpu_layers
        self._threads = threads if threads is not None else SETTINGS.threads
        self._boot_timeout = boot_timeout_s or SETTINGS.boot_timeout_s
        self._verbosity = verbosity
        self._client: httpx.AsyncClient | None = None

    # ---------------------------------------------------------------- lifecycle

    @property
    def resolved(self) -> ResolvedModel:
        """The resolved weights; raises if `load()` has not run."""
        if self._resolved is None:
            raise ProviderError(f"model {self.model!r} is not loaded")
        return self._resolved

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    @property
    def load_ms(self) -> float | None:
        """Wall time of the last cold start, in milliseconds."""
        return self._load_ms

    def command(self, gguf_path) -> list[str]:
        """The exact llama-server invocation, exposed for `info` and debugging."""
        exe = llama_server_exe()
        cmd = [
            str(exe),
            "--model",
            str(gguf_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self._port),
            "--ctx-size",
            str(self._context_size),
            "--n-gpu-layers",
            str(self._gpu_layers),
            # Verbosity 4 is the level at which llama.cpp reports the selected
            # device and the offloaded layer count. Without it the server starts
            # silently and we cannot prove which backend actually served.
            "--verbosity",
            str(self._verbosity),
        ]
        if self._threads:
            cmd += ["--threads", str(self._threads)]
        return cmd

    async def load(self) -> None:
        """Resolve weights, start llama-server, and wait until it serves.

        Raises `ProviderError` with the tail of the subprocess log when boot
        times out, because "the server did not come up" is only actionable if
        you can see why.
        """
        if await self.is_ready():
            return

        await self.unload()

        exe = llama_server_exe()
        if not exe.is_file():
            raise ProviderError(
                f"llama-server not found at {exe}. Run scripts/setup_windows.ps1 to download the binaries."
            )

        self._resolved = resolve(self.model)
        if not self._resolved.gguf_path.is_file():
            raise ProviderError(f"GGUF weights not found: {self._resolved.gguf_path}")

        self._port = _find_free_port(self._port or None)
        self._log.clear()
        self._evidence.clear()
        # Captured locally so cleanup inside the except branch cannot invalidate
        # it; `unload()` resets the instance field, and an earlier version
        # crashed here with a TypeError that hid the real boot failure.
        started = time.perf_counter()
        self._load_started_at = started

        cmd = self.command(self._resolved.gguf_path)
        # Hide the console window that Windows would otherwise flash per server.
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(exe.parent),
                creationflags=creationflags,
            )
        except OSError as exc:
            raise ProviderError(f"failed to start llama-server: {exc}") from exc

        self._reader = threading.Thread(
            target=_log_stream, args=(self._process.stdout, self._log, self._evidence), daemon=True
        )
        self._reader.start()

        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=SETTINGS.request_timeout_s)

        try:
            await self._await_health()
        except ProviderError:
            # Record how far the boot got before tearing down; a failed load is
            # exactly when that timing matters.
            self._load_ms = (time.perf_counter() - started) * 1000
            await self.unload()
            raise
        else:
            self._load_ms = (time.perf_counter() - started) * 1000

    async def _await_health(self) -> None:
        """Poll /health until the model is resident or the boot deadline passes."""
        assert self._client is not None
        deadline = time.perf_counter() + self._boot_timeout
        last_error = "no response"

        while time.perf_counter() < deadline:
            if self._process is not None and self._process.poll() is not None:
                raise ProviderError(
                    f"llama-server exited with code {self._process.returncode} during startup:\n{self.log_tail()}"
                )
            try:
                response = await self._client.get("/health", timeout=5.0)
                if response.status_code == 200:
                    return
                last_error = f"HTTP {response.status_code}"
            except (httpx.HTTPError, OSError) as exc:
                last_error = str(exc)
            await asyncio.sleep(0.4)

        raise ProviderError(
            f"llama-server did not become healthy within {self._boot_timeout:.0f}s "
            f"(last error: {last_error}).\nLog tail:\n{self.log_tail()}"
        )

    async def unload(self) -> None:
        """Shut the server down cleanly, escalating only if it ignores us."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=5)

        if self._reader is not None:
            self._reader.join(timeout=2)
            self._reader = None

        self._resolved = None
        self._load_started_at = None

    async def is_ready(self) -> bool:
        """True when a server process is alive and reports itself healthy."""
        if self._process is None or self._process.poll() is not None:
            return False
        if self._client is None:
            return False
        try:
            response = await self._client.get("/health", timeout=3.0)
        except (httpx.HTTPError, OSError):
            return False
        return response.status_code == 200

    async def swap_model(self, model: str) -> None:
        """Replace the hosted model, restarting the server."""
        await self.unload()
        self.model = model
        await self.load()

    # ---------------------------------------------------------------- telemetry

    def log_tail(self, lines: int = 25) -> str:
        """Most recent subprocess output, for error messages and reports."""
        return "\n".join(list(self._log)[-lines:])

    def backend_info(self) -> dict[str, Any]:
        """The device actually serving requests, with llama.cpp's own evidence."""
        info = dict(self._backend.as_dict())
        info["provider"] = self.name
        info["model"] = self.model
        info["gguf_path"] = str(self._resolved.gguf_path) if self._resolved else None
        info["weights_digest"] = self._resolved.digest if self._resolved else None
        info["context_size"] = self._context_size
        info["load_ms"] = round(self._load_ms, 1) if self._load_ms else None
        info["base_url"] = self.base_url if self._process else None
        info["process_alive"] = bool(self._process and self._process.poll() is None)

        evidence = list(self._evidence)
        info["offload_evidence"] = evidence[-8:]
        # The server log wins over discovery if the two disagree: it describes the
        # run that is actually serving, not a probe from a moment ago.
        backend_terms = ("vulkan", "cuda", "hip", "sycl", "metal")
        info["gpu_confirmed_by_server_log"] = any(
            any(term in line.lower() for term in backend_terms) for line in evidence
        )
        if not info["gpu_confirmed_by_server_log"] and info["kind"] != "cpu":
            info["kind"] = "cpu"
            info["gpu"] = None
            info["gpu_layers"] = 0
            info["warning"] = (
                "A GPU was detected during discovery but the running server log shows no GPU "
                "offload. Reporting CPU to avoid claiming an acceleration that did not happen. "
                f"Startup log tail:\n{self.log_tail(15)}"
            )
        return info

    # ---------------------------------------------------------------- generation

    def _payload(self, message: ChatMessage, params: GenerationParams) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [message.as_dict()],
            "stream": True,
            "stream_options": {"include_usage": True},
            # Qwen3-style hybrid templates key their reasoning mode off this
            # kwarg rather than a prompt suffix.
            "chat_template_kwargs": {"enable_thinking": params.enable_thinking},
            **params.as_dict(),
        }

    async def stream(self, message: ChatMessage, params: GenerationParams) -> AsyncIterator[StreamChunk]:
        """Yield chunks from llama-server's OpenAI-compatible SSE endpoint."""
        if not await self.is_ready():
            raise ProviderError(f"llama-server for {self.model!r} is not running")

        assert self._client is not None
        token_count = 0

        try:
            async with self._client.stream(
                "POST", "/v1/chat/completions", json=self._payload(message, params)
            ) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    raise ProviderError(
                        f"llama-server returned HTTP {response.status_code}: {body.decode('utf-8', 'replace')[:400]}"
                    )

                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        yield StreamChunk(text="", done=True, token_count=token_count)
                        return

                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    # llama-server reports cumulative usage on the final chunk.
                    usage = event.get("usage") or {}
                    if usage:
                        timings = event.get("timings") or {}
                        yield StreamChunk(
                            text="",
                            done=False,
                            token_count=0,
                            raw={
                                "prompt_tokens": usage.get("prompt_tokens", 0),
                                "completion_tokens": usage.get("completion_tokens", 0),
                                "total_tokens": usage.get("total_tokens", 0),
                                "prompt_per_second": timings.get("prompt_per_second"),
                                "predicted_per_second": timings.get("predicted_per_second"),
                            },
                        )

                    for choice in event.get("choices", []):
                        delta = choice.get("delta") or {}
                        piece = delta.get("content")
                        # Hybrid reasoning models stream the thought separately;
                        # silently dropping it would hide most of the output.
                        thought = delta.get("reasoning_content") or delta.get("reasoning")
                        if piece:
                            token_count += 1
                            yield StreamChunk(text=piece, token_count=1)
                        elif thought:
                            token_count += 1
                            yield StreamChunk(text="", token_count=1, reasoning=thought)

        except httpx.HTTPError as exc:
            raise ProviderError(f"request to llama-server failed: {exc}") from exc

        yield StreamChunk(text="", done=True, token_count=token_count)

    # ------------------------------------------------------------------ context

    async def __aenter__(self) -> LlamaCppProvider:
        await self.load()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.unload()

    def __repr__(self) -> str:
        state = "ready" if (self._process and self._process.poll() is None) else "stopped"
        return f"<LlamaCppProvider {self.model} {state} backend={self._backend.kind}>"