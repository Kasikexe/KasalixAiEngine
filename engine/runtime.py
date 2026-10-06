"""The engine facade: one object the API and CLI talk to.

`LLM` owns the currently loaded provider, serialises access to it, and keeps
counters. Everything above this layer (HTTP API, CLI, and later the benchmark)
uses this and never touches a provider directly.

V1 is deliberately single-turn: a request carries one user message and the
model never sees prior turns. That keeps V1 honest about what it is — the goal
is to measure an engine, not to build a chat memory system.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from . import backend as backend_mod
from .config import PATHS, SETTINGS
from .providers.base import ChatMessage, Generation, GenerationParams, Provider, ProviderError
from .providers.llamacpp import LlamaCppProvider


@dataclass
class EngineStats:
    """Counters for the lifetime of this process."""

    requests: int = 0
    errors: int = 0
    streamed_chunks: int = 0
    completion_tokens: int = 0
    total_ms: float = 0.0
    mean_ttft_ms: float | None = None
    """Running mean of time-to-first-token, or None before the first request."""

    model_loads: int = 0
    model_load_ms: float = 0.0
    started_at: float = field(default_factory=time.time)

    @property
    def uptime_s(self) -> float:
        return time.time() - self.started_at

    def record_request(self, *, completion_tokens: int, total_ms: float, ttft_ms: float | None) -> None:
        """Fold one completed request into the aggregates."""
        self.requests += 1
        self.completion_tokens += completion_tokens
        self.total_ms += total_ms
        if ttft_ms is not None:
            previous = self.mean_ttft_ms or 0.0
            self.mean_ttft_ms = previous + (ttft_ms - previous) / self.requests

    def record_generation(self, generation: Generation) -> None:
        self.record_request(
            completion_tokens=generation.completion_tokens,
            total_ms=generation.total_ms,
            ttft_ms=generation.time_to_first_token_ms,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "errors": self.errors,
            "streamed_chunks": self.streamed_chunks,
            "completion_tokens": self.completion_tokens,
            "mean_total_ms": round(self.total_ms / self.requests, 2) if self.requests else 0.0,
            "mean_ttft_ms": round(self.mean_ttft_ms, 2) if self.mean_ttft_ms else None,
            "mean_tokens_per_second": round(self.completion_tokens / (self.total_ms / 1000), 3)
            if self.total_ms > 0
            else 0.0,
            "model_loads": self.model_loads,
            "mean_model_load_ms": round(self.model_load_ms / self.model_loads, 1)
            if self.model_loads
            else None,
            "uptime_s": round(self.uptime_s, 1),
        }


class LLM:
    """Owns one loaded provider and exposes generation to callers."""

    def __init__(self, model: str | None = None, **provider_kwargs: Any) -> None:
        self._model_name = model or SETTINGS.default_model
        self._provider_kwargs = provider_kwargs
        self._provider: Provider | None = None
        self._lock = asyncio.Lock()
        self.stats = EngineStats()

    # ----------------------------------------------------------------- state

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        return self._provider is not None

    async def is_ready(self) -> bool:
        return bool(self._provider and await self._provider.is_ready())

    # ------------------------------------------------------------- lifecycle

    async def load(self, model: str | None = None) -> None:
        """Start a server for `model`, replacing any currently loaded one."""
        target = model or self._model_name
        async with self._lock:
            if self._provider is not None:
                await self._provider.unload()
                self._provider = None

            provider = LlamaCppProvider(target, **self._provider_kwargs)
            try:
                await provider.load()
            except ProviderError:
                raise
            self._provider = provider
            self._model_name = target
            self.stats.model_loads += 1
            load_ms = getattr(provider, "load_ms", None)
            if load_ms:
                self.stats.model_load_ms += load_ms

    async def swap(self, model: str) -> None:
        """Swap to a different model, reusing the running process when possible."""
        if self._provider is not None and isinstance(self._provider, LlamaCppProvider):
            async with self._lock:
                await self._provider.swap_model(model)
                self._model_name = model
                self.stats.model_loads += 1
                load_ms = self._provider.load_ms
                if load_ms:
                    self.stats.model_load_ms += load_ms
            return
        await self.load(model)

    async def unload(self) -> None:
        """Release the model and stop the server."""
        async with self._lock:
            if self._provider is not None:
                await self._provider.unload()
                self._provider = None

    async def warm(self) -> bool:
        """Ensure a model is loaded so the first real request is not cold."""
        if self._provider is not None and await self._provider.is_ready():
            return True
        await self.load()
        return await self.is_ready()

    # ------------------------------------------------------------ generation

    def _require(self) -> Provider:
        if self._provider is None:
            raise ProviderError(
                f"no model loaded (requested {self._model_name!r}); call warm()/load() or POST /v1/load first"
            )
        return self._provider

    async def chat(self, prompt: str, params: GenerationParams | None = None) -> Generation:
        """Run a single-turn completion and return the full result."""
        provider = self._require()
        params = params or GenerationParams()
        try:
            generation = await provider.generate(ChatMessage(role="user", content=prompt), params)
        except ProviderError:
            self.stats.errors += 1
            raise
        self.stats.record_generation(generation)
        return generation

    async def stream(
        self, prompt: str, params: GenerationParams | None = None
    ) -> AsyncIterator[StreamEvent]:
        """Stream a single-turn completion as `StreamEvent`s."""
        provider = self._require()
        params = params or GenerationParams()
        started = time.perf_counter()
        first_token_at: float | None = None
        collected: list[str] = []
        reasoning: list[str] = []
        token_count = 0
        usage: dict[str, Any] = {}

        try:
            async for chunk in provider.stream(ChatMessage(role="user", content=prompt), params):
                if first_token_at is None and (chunk.text or chunk.reasoning):
                    first_token_at = time.perf_counter()
                if chunk.raw:
                    usage.update(chunk.raw)
                if chunk.text:
                    collected.append(chunk.text)
                    token_count += chunk.token_count or 1
                    self.stats.streamed_chunks += 1
                    yield StreamEvent(text=chunk.text, done=False)
                elif chunk.reasoning:
                    reasoning.append(chunk.reasoning)
                    token_count += chunk.token_count or 1
                    self.stats.streamed_chunks += 1
                    yield StreamEvent(text="", done=False, reasoning=chunk.reasoning)
        except ProviderError:
            self.stats.errors += 1
            raise

        ended = time.perf_counter()
        ttft_ms = (first_token_at - started) * 1000 if first_token_at else None
        decode_start = first_token_at or started
        completion_tokens = int(usage.get("completion_tokens", 0) or token_count)

        self.stats.record_request(
            completion_tokens=completion_tokens,
            total_ms=(ended - started) * 1000,
            ttft_ms=ttft_ms,
        )

        yield StreamEvent(
            text="",
            done=True,
            text_full="".join(collected),
            reasoning_full="".join(reasoning),
            completion_tokens=completion_tokens,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            time_to_first_token_ms=ttft_ms,
            total_ms=(ended - started) * 1000,
            tokens_per_second=(completion_tokens / ((ended - decode_start)) if (ended - decode_start) > 0 else 0.0),
            prompt_tokens_per_second=usage.get("prompt_per_second"),
        )

    # ------------------------------------------------------------- telemetry

    def backend_info(self) -> dict[str, Any]:
        """Device actually serving requests, plus paths and settings."""
        if self._provider is None:
            detected = backend_mod.detect(SETTINGS.gpu_layers)
            info = dict(detected.as_dict())
            info["provider"] = "none"
            info["model"] = self._model_name
            info["process_alive"] = False
            info["note"] = "No model is loaded; this is device discovery output, not a running server."
            return info
        return self._provider.backend_info()

    def info(self) -> dict[str, Any]:
        """Everything `kasalix-engine info` and `/metrics` report."""
        return {
            "engine": "kasalix-ai-engine",
            "version": "0.1.0",
            "model": self._model_name,
            "loaded": self.is_loaded,
            "backend": self.backend_info(),
            "settings": {
                "context_size": SETTINGS.context_size,
                "gpu_layers": SETTINGS.gpu_layers,
                "threads": SETTINGS.threads or "auto",
                "requested_backend": SETTINGS.backend,
                "host": SETTINGS.host,
                "port": SETTINGS.port,
            },
            "paths": PATHS.as_dict(),
            "stats": self.stats.as_dict(),
        }


@dataclass
class StreamEvent:
    """One event emitted by `LLM.stream`; the last carries final statistics."""

    text: str
    done: bool = False
    text_full: str = ""
    reasoning: str = ""
    reasoning_full: str = ""
    completion_tokens: int = 0
    prompt_tokens: int = 0
    time_to_first_token_ms: float | None = None
    total_ms: float = 0.0
    tokens_per_second: float = 0.0
    prompt_tokens_per_second: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "done": self.done,
            "completion_tokens": self.completion_tokens,
            "prompt_tokens": self.prompt_tokens,
            "time_to_first_token_ms": (
                round(self.time_to_first_token_ms, 2) if self.time_to_first_token_ms else None
            ),
            "total_ms": round(self.total_ms, 2),
            "tokens_per_second": round(self.tokens_per_second, 3),
            "prompt_tokens_per_second": (
                round(self.prompt_tokens_per_second, 3) if self.prompt_tokens_per_second else None
            ),
            "reasoning": self.reasoning_full,
        }