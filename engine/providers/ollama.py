"""Ollama provider: the control group, behind the same interface as our engine.

This exists so the benchmark compares two *providers* rather than two bespoke
scripts. Anything the runner measures goes through `Provider.stream()`, so the
A/B is symmetric by construction: neither engine gets bespoke instrumentation
the other lacks.

Ollama is not a runtime dependency of the engine. Only `bench/` imports this
module; if Ollama is missing, `probe()` reports that and the runner compares
whichever engines are available.

The backend is read from `ollama ps`, not assumed. Ollama reports a PROCESSOR
column that says `100% GPU` or `CPU`, and that string is recorded in the report
even when it is unflattering — a CPU-bound Ollama result is exactly the kind of
finding the benchmark exists to surface.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import shutil
import subprocess
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import SETTINGS
from .base import ChatMessage, GenerationParams, Provider, ProviderError, StreamChunk

# `ollama ps` prints a table; the column that matters is located by this name.
PROCESSOR_COLUMN = "PROCESSOR"


class OllamaProvider(Provider):
    """Talks to a running Ollama daemon over its native /api/chat endpoint."""

    name = "ollama"

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        keep_alive: str | None = "30m",
        request_timeout_s: float | None = None,
    ) -> None:
        super().__init__(model)
        self.base_url = (base_url or SETTINGS.ollama_base_url).rstrip("/")
        # Ollama unloads a model after an idle window; pinning it makes the warm
        # runs genuinely warm. Cold runs override this with 0.
        self.keep_alive = keep_alive
        self._request_timeout_s = request_timeout_s or SETTINGS.request_timeout_s
        self._client: httpx.AsyncClient | None = None
        self._backend_raw = ""

    # ---------------------------------------------------------------- lifecycle

    async def load(self) -> None:
        """Ollama has no explicit load step; check the daemon is reachable."""
        if self._client is not None:
            return
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=self._request_timeout_s)
        try:
            response = await self._client.get("/api/tags", timeout=10.0)
        except (httpx.HTTPError, OSError) as exc:
            await self.unload()
            raise ProviderError(f"cannot reach Ollama at {self.base_url}: {exc}") from exc
        if response.status_code != 200:
            await self.unload()
            raise ProviderError(f"Ollama returned HTTP {response.status_code} for /api/tags")

    async def unload(self) -> None:
        """Ask Ollama to release the model, then drop the connection."""
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.post(
                    "/api/generate",
                    json={"model": self.model, "keep_alive": 0},
                    timeout=30.0,
                )
            await self._client.aclose()
            self._client = None

    async def is_ready(self) -> bool:
        """Ready when the daemon answers; the model loads on first request."""
        if self._client is None:
            return False
        try:
            response = await self._client.get("/api/tags", timeout=5.0)
        except (httpx.HTTPError, OSError):
            return False
        if response.status_code != 200:
            return False
        names = {entry.get("name", "") for entry in response.json().get("models", [])}
        return any(name == self.model or name.split(":")[0] == self.model.split(":")[0] for name in names)

    # ---------------------------------------------------------------- telemetry

    def _read_ps(self) -> str:
        """Run `ollama ps` and return its raw output."""
        exe = shutil.which("ollama")
        if not exe:
            return ""
        try:
            proc = subprocess.run(
                [exe, "ps"], capture_output=True, text=True, timeout=30, errors="replace"
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return (proc.stdout or "") + (proc.stderr or "")

    def parse_ps(self, text: str) -> dict[str, str]:
        """Parse `ollama ps` into the row for our model.

        Columns are located by their character offsets in the header row, not by
        token index. Two earlier attempts were wrong and both would have lied in
        the direction that flatters this project:

        * a four-column assumption read `5.1` from SIZE as the processor;
        * a token-index assumption read `GB` as the processor, because the SIZE
          value `5.1 GB` is two whitespace-separated tokens and shifted every
          later column by one.

        `ollama ps` prints a column-aligned table, so slicing the data line at
        the header's column boundaries is what actually holds. The raw
        PROCESSOR value is returned verbatim (`100% GPU`, `CPU`, `100% GPU/CPU`)
        so the report can quote it instead of interpreting it.
        """
        lines = [line for line in text.splitlines() if line.strip()]
        if len(lines) < 2:
            return {}

        header_line, data_line = lines[0], lines[1]

        # Character offset where each header column begins.
        starts: list[tuple[str, int]] = [
            (match.group(0).upper(), match.start())
            for match in re.finditer(r"\S+", header_line)
        ]
        names = [name for name, _ in starts]
        if PROCESSOR_COLUMN not in names:
            return {"_error": f"no {PROCESSOR_COLUMN} column in `ollama ps` header",
                    "_header": header_line.strip()}

        def column_value(name: str) -> str:
            if name not in names:
                return ""
            index = names.index(name)
            start = starts[index][1]
            end = starts[index + 1][1] if index + 1 < len(starts) else len(data_line)
            return data_line[start:end].strip()

        return {
            "name": column_value("NAME"),
            "id": column_value("ID"),
            "size": column_value("SIZE"),
            "processor": column_value(PROCESSOR_COLUMN),
            "context": column_value("CONTEXT"),
        }

    def backend_info(self) -> dict[str, Any]:
        """Report the device Ollama is using, read from `ollama ps`.

        `ollama ps` only lists loaded models, so an empty result after a request
        means either the model is not resident or the daemon is unreachable. That
        ambiguity is reported rather than papered over.
        """
        text = self._read_ps()
        self._backend_raw = text
        row = self.parse_ps(text)
        processor = row.get("processor")
        parse_error = row.get("_error")
        return {
            "provider": self.name,
            "model": self.model,
            "kind": "ollama",
            "ollama_processor": processor,
            "ollama_uses_gpu": bool(processor and "gpu" in processor.lower()),
            "ollama_ps_row": row,
            "ollama_ps_parse_error": parse_error,
            "base_url": self.base_url,
            "raw_output": text,
            "error": None if processor else (
                "ollama ps did not list this model; it may not be resident, or the "
                "daemon may be idle-unloading it"
            ),
            "note": (
                "PROCESSOR column read verbatim from `ollama ps`. "
                "Ollama controls this internally and does not expose a backend flag."
            ),
        }

    async def refresh_backend(self) -> dict[str, Any]:
        """Backend info with `ollama ps` sampled right now."""
        return self.backend_info()

    # ---------------------------------------------------------------- generation

    def _payload(self, message: ChatMessage, params: GenerationParams) -> dict[str, Any]:
        options = params.as_dict()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [message.as_dict()],
            "stream": True,
            # Disabling thinking on BOTH engines is what makes the comparison
            # meaningful; Qwen3-style models otherwise emit a reasoning block
            # that dominates the token count on one side only.
            "think": params.enable_thinking,
            "options": options,
        }
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive
        return payload

    async def stream(self, message: ChatMessage, params: GenerationParams) -> AsyncIterator[StreamChunk]:
        """Yield chunks from Ollama's NDJSON streaming /api/chat response."""
        if self._client is None:
            await self.load()
        assert self._client is not None

        token_count = 0
        prompt_tokens = 0

        try:
            async with self._client.stream(
                "POST", "/api/chat", json=self._payload(message, params)
            ) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    raise ProviderError(
                        f"Ollama returned HTTP {response.status_code}: {body.decode('utf-8', 'replace')[:400]}"
                    )

                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if event.get("error"):
                        raise ProviderError(f"Ollama error: {event['error']}")

                    message_payload = event.get("message") or {}
                    thought = message_payload.get("thinking") or ""
                    piece = message_payload.get("content") or ""

                    if piece:
                        token_count += 1
                        yield StreamChunk(text=piece, token_count=1)
                    elif thought:
                        token_count += 1
                        yield StreamChunk(text="", token_count=1, reasoning=thought)

                    if event.get("done"):
                        # Ollama reports cumulative counts on the final frame.
                        prompt_tokens = int(event.get("prompt_eval_count") or 0)
                        completion_tokens = int(event.get("eval_count") or 0)
                        eval_ms = float(event.get("eval_duration") or 0) / 1e6
                        prompt_ms = float(event.get("prompt_eval_duration") or 0) / 1e6
                        yield StreamChunk(
                            text="",
                            done=True,
                            token_count=token_count,
                            raw={
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                # Ollama reports nanoseconds; convert to per-second
                                # rates matching llama.cpp's `timings` fields.
                                "prompt_per_second": (
                                    (prompt_tokens / (prompt_ms / 1000)) if prompt_ms > 0 else None
                                ),
                                "predicted_per_second": (
                                    (completion_tokens / (eval_ms / 1000)) if eval_ms > 0 else None
                                ),
                            },
                        )
                        return

        except httpx.HTTPError as exc:
            raise ProviderError(f"request to Ollama failed: {exc}") from exc

        # Stream ended without a done frame; still report what we counted.
        yield StreamChunk(text="", done=True, token_count=token_count)

    async def __aenter__(self) -> OllamaProvider:
        await self.load()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.unload()

    def __repr__(self) -> str:
        return f"<OllamaProvider {self.model} at {self.base_url}>"


async def probe(base_url: str | None = None) -> dict[str, Any]:
    """Check whether a usable Ollama daemon exists.

    Returns a dict rather than raising, so the runner can report "Ollama not
    available" and still benchmark our engine alone.
    """
    url = (base_url or SETTINGS.ollama_base_url).rstrip("/")
    exe = shutil.which("ollama")
    if not exe:
        return {"available": False, "reason": "ollama executable not found on PATH", "base_url": url}
    try:
        async with httpx.AsyncClient(base_url=url, timeout=10.0) as client:
            response = await client.get("/api/tags")
        if response.status_code != 200:
            return {"available": False, "reason": f"HTTP {response.status_code}", "base_url": url}
        models = [entry.get("name") for entry in response.json().get("models", [])]
    except (httpx.HTTPError, OSError) as exc:
        return {"available": False, "reason": f"cannot reach {url}: {exc}", "base_url": url}

    version = ""
    with contextlib.suppress(Exception):
        version = subprocess.run(
            [exe, "--version"], capture_output=True, text=True, timeout=20
        ).stdout.strip()

    return {"available": True, "base_url": url, "version": version, "models": models}