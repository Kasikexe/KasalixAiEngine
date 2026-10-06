"""Provider interface for inference backends.

A provider owns a model and turns chat requests into text. The engine talks only
to this interface, so adding a backend (a different llama.cpp build, a remote
OpenAI-compatible endpoint, an image generator in a later version) means
implementing one class rather than editing the runtime.

Two rules the interface enforces:

* `stream()` is the primitive and `generate()` is built on it. Implementing
  streaming once means both paths get identical token accounting, which is what
  the benchmark measures.
* `backend_info()` must describe the device *actually serving requests*, never
  an assumed default.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ChatMessage:
    """One message. V1 is single-turn, so callers pass one of these."""

    role: str = "user"
    content: str = ""

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class GenerationParams:
    """Sampling parameters passed through to the backend."""

    temperature: float = 0.8
    top_p: float = 0.95
    max_tokens: int = 256
    stop: list[str] = field(default_factory=list)
    seed: int | None = None
    enable_thinking: bool = False
    """Reasoning-mode toggle for hybrid models (Qwen3 and friends).

    Defaults to off. Several recent models emit a `<think>` block before their
    answer, which inflates token counts and latency and makes two engines look
    different when only their thinking settings were. V1 compares engines, so
    thinking is off unless a caller asks for it.
    """

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        if self.stop:
            payload["stop"] = self.stop
        if self.seed is not None:
            payload["seed"] = self.seed
        return payload


@dataclass
class Generation:
    """A completed generation plus the timings the benchmark records."""

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    time_to_first_token_ms: float | None = None
    total_ms: float = 0.0
    tokens_per_second: float = 0.0
    reasoning: str = ""
    """Chain-of-thought text, when the model emits any and it was not suppressed."""

    prompt_tokens_per_second: float | None = None
    """Prefill rate, taken from the backend's own timings when it reports them."""

    raw: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "time_to_first_token_ms": (
                round(self.time_to_first_token_ms, 2) if self.time_to_first_token_ms else None
            ),
            "total_ms": round(self.total_ms, 2),
            "tokens_per_second": round(self.tokens_per_second, 3),
            "prompt_tokens_per_second": (
                round(self.prompt_tokens_per_second, 3) if self.prompt_tokens_per_second else None
            ),
            "reasoning": self.reasoning,
        }


@dataclass
class StreamChunk:
    """One streamed piece of a generation."""

    text: str
    done: bool = False
    token_count: int = 0
    reasoning: str = ""
    """Chain-of-thought fragment, kept separate from the answer."""

    raw: dict[str, Any] = field(default_factory=dict)


class ProviderError(RuntimeError):
    """Raised when a backend fails in a way the caller should see."""


class Provider(ABC):
    """An inference backend owning at most one loaded model at a time."""

    #: Short identifier used in reports, e.g. `kasalix-llamacpp`.
    name: str = "provider"

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    async def load(self) -> None:
        """Make the model ready to serve requests. Idempotent."""

    @abstractmethod
    async def unload(self) -> None:
        """Release the model and any resources it holds. Idempotent."""

    @abstractmethod
    async def is_ready(self) -> bool:
        """Whether the backend can serve a request right now."""

    @abstractmethod
    async def stream(self, message: ChatMessage, params: GenerationParams) -> AsyncIterator[StreamChunk]:
        """Yield chunks as they are produced. The core primitive."""

    @abstractmethod
    def backend_info(self) -> dict[str, Any]:
        """The device actually serving requests, plus evidence for it."""

    async def generate(self, message: ChatMessage, params: GenerationParams) -> Generation:
        """Collect `stream()` into a single result, timing as we go.

        Timing lives here rather than in each backend so every provider reports
        time-to-first-token and throughput the same way.
        """
        started = time.perf_counter()
        first_token_at: float | None = None
        pieces: list[str] = []
        reasoning: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        raw: dict[str, Any] = {}

        async for chunk in self.stream(message, params):
            if first_token_at is None and (chunk.text or chunk.reasoning):
                first_token_at = time.perf_counter()
            if chunk.text:
                pieces.append(chunk.text)
            if chunk.reasoning:
                reasoning.append(chunk.reasoning)
            completion_tokens += chunk.token_count or 0
            if chunk.raw:
                raw = {**raw, **chunk.raw}
            prompt_tokens = prompt_tokens or int(raw.get("prompt_tokens", 0) or 0)

        ended = time.perf_counter()
        total_ms = (ended - started) * 1000
        ttft_ms = (first_token_at - started) * 1000 if first_token_at else None

        # Prefer the backend's authoritative token counts when it reports usage;
        # streamed chunk counting is only a fallback and can drift.
        usage_completion = int(raw.get("completion_tokens", 0) or 0)
        if usage_completion:
            completion_tokens = usage_completion

        # Throughput is measured over decode only, so prefill time does not
        # dilute the number.
        decode_start = first_token_at or started
        decode_ms = (ended - decode_start) * 1000
        tps = (completion_tokens / (decode_ms / 1000)) if decode_ms > 0 else 0.0

        return Generation(
            text="".join(pieces),
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            time_to_first_token_ms=ttft_ms,
            total_ms=total_ms,
            tokens_per_second=tps,
            reasoning="".join(reasoning),
            prompt_tokens_per_second=raw.get("prompt_per_second"),
            raw=raw,
        )

    async def __aenter__(self) -> Provider:
        await self.load()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.unload()