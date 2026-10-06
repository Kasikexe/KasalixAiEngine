"""OpenAI-compatible HTTP API for the Kasalix AI Engine.

The goal is drop-in compatibility: a client written against OpenAI's chat
completions API can point at this engine unchanged. `POST /v1/chat/completions`
therefore speaks the same request/response shape and the same SSE framing.

V1 is single-turn by design, so `messages` may only contain a final user
message. Rather than silently ignoring earlier turns — which would produce
mismatched quality comparisons — the API rejects them with a clear 400.

Kasalix-specific routes (`/health`, `/metrics`, `/v1/load`) sit alongside the
OpenAI surface and report which backend is really in use.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import backend as backend_mod
from .config import PATHS, SETTINGS
from .providers.base import GenerationParams, ProviderError
from .registry import ModelNotFoundError, list_models, resolve
from .runtime import LLM

# Identifier reported to OpenAI-compatible clients.
SYSTEM_FINGERPRINT = "kasalix-ai-engine/0.1.0"


class ChatMessageIn(BaseModel):
    role: Literal["system", "user", "assistant"] = "user"
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = Field(default=None, description="Model name; defaults to the loaded model.")
    messages: list[ChatMessageIn]
    stream: bool = False
    temperature: float = 0.8
    top_p: float = 0.95
    max_tokens: int = Field(default=256, ge=1, le=8192)
    stop: list[str] | str | None = None
    seed: int | None = None
    think: bool = Field(
        default=False,
        description=(
            "Enable the model's reasoning/thinking block. Off by default so token counts "
            "and latency are comparable between engines."
        ),
    )

    def to_params(self) -> GenerationParams:
        stops = self.stop if isinstance(self.stop, list) else ([self.stop] if self.stop else [])
        return GenerationParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stop=stops,
            seed=self.seed,
            enable_thinking=self.think,
        )


class LoadRequest(BaseModel):
    model: str = Field(default_factory=lambda: SETTINGS.default_model)


def _last_user_message(messages: list[ChatMessageIn]) -> str:
    """Validate single-turn semantics and return the prompt to answer."""
    users = [m for m in messages if m.role == "user"]
    if not users:
        raise HTTPException(status_code=400, detail="messages must contain at least one user message")
    if len(messages) > 1:
        raise HTTPException(
            status_code=400,
            detail=(
                "KasalixAiEngine V1 is single-turn and does not manage conversation context. "
                f"Received {len(messages)} messages; send only the final user message."
            ),
        )
    return users[-1].content


def _usage(completion_tokens: int, prompt_tokens: int, ttft_ms: float | None) -> dict[str, Any]:
    usage: dict[str, Any] = {"completion_tokens": completion_tokens, "prompt_tokens": prompt_tokens}
    if ttft_ms is not None:
        usage["kasalix"] = {"time_to_first_token_ms": round(ttft_ms, 2)}
    return usage


def create_app(llm: LLM | None = None, warm_on_start: bool = False) -> FastAPI:
    """Build the FastAPI application around an engine instance."""
    engine = llm or LLM()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if warm_on_start:
            try:
                await engine.warm()
            except (ProviderError, ModelNotFoundError) as exc:
                # Startup must still expose /health so the failure is visible
                # over HTTP rather than only in the terminal.
                app.state.startup_error = str(exc)
        yield
        await engine.unload()

    app = FastAPI(
        title="Kasalix AI Engine",
        version="0.1.0",
        description="Self-hosted LLM inference engine (V1, single-turn).",
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.startup_error = None

    @app.get("/health")
    async def health() -> dict[str, Any]:
        """Liveness plus the backend actually serving requests."""
        ready = await engine.is_ready()
        payload: dict[str, Any] = {
            "status": "ok" if ready else "starting",
            "engine": "kasalix-ai-engine",
            "version": "0.1.0",
            "model": engine.model_name,
            "model_loaded": engine.is_loaded,
            "ready": ready,
            "backend": engine.backend_info(),
            "uptime_s": round(engine.stats.uptime_s, 1),
        }
        if app.state.startup_error:
            payload["startup_error"] = app.state.startup_error
        return payload

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        """Full engine telemetry, including request counters and device detail."""
        return engine.info()

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        """OpenAI-compatible model list, built from resolvable weights."""
        data: list[dict[str, Any]] = []
        loaded = engine.model_name
        for entry in list_models():
            data.append(
                {
                    "id": entry.id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "kasalix",
                    "root": entry.path,
                    "weights_source": entry.source,
                    "weights_digest": entry.digest,
                    "loaded": entry.id == loaded,
                }
            )
        return {"object": "list", "data": data}

    @app.post("/v1/load")
    async def load(request: LoadRequest) -> dict[str, Any]:
        """Load (or swap to) a model, loading it into VRAM/RAM."""
        try:
            resolved = resolve(request.model)
        except ModelNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        try:
            await engine.swap(request.model)
        except ProviderError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except ModelNotFoundError as exc:
            # The weights could have disappeared between resolve() and swap.
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return {
            "model": request.model,
            "gguf_path": str(resolved.gguf_path),
            "weights_digest": resolved.digest,
            "backend": engine.backend_info(),
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest):
        """OpenAI-compatible chat completion, streaming or buffered."""
        prompt = _last_user_message(request.messages)
        params = request.to_params()
        created = int(time.time())

        if request.stream:
            return StreamingResponse(
                _stream(engine, prompt, params, created),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            generation = await engine.chat(prompt, params)
        except ProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return {
            "id": f"chatcmpl-{created}",
            "object": "chat.completion",
            "created": created,
            "model": generation.model,
            "system_fingerprint": SYSTEM_FINGERPRINT,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": generation.text},
                    "finish_reason": "stop",
                    "kasalix": {
                        "time_to_first_token_ms": (
                            round(generation.time_to_first_token_ms, 2)
                            if generation.time_to_first_token_ms
                            else None
                        ),
                        "total_ms": round(generation.total_ms, 2),
                        "tokens_per_second": round(generation.tokens_per_second, 3),
                        "prompt_tokens_per_second": (
                            round(generation.prompt_tokens_per_second, 3)
                            if generation.prompt_tokens_per_second
                            else None
                        ),
                        "reasoning": generation.reasoning,
                        "backend": engine.backend_info().get("kind"),
                        "device": (engine.backend_info().get("gpu") or {}).get("description"),
                    },
                }
            ],
            "usage": _usage(generation.completion_tokens, generation.prompt_tokens,
                            generation.time_to_first_token_ms),
        }

    async def _sse(payload: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(payload)}\n\n".encode()

    async def _stream(
        engine: LLM, prompt: str, params: GenerationParams, created: int
    ) -> AsyncIterator[bytes]:
        """Emit OpenAI-shaped SSE frames, finishing with usage and [DONE]."""
        completion_id = f"chatcmpl-{created}"
        try:
            async for event in engine.stream(prompt, params):
                if event.done:
                    yield await _sse(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.model_name,
                            "choices": [],
                            "usage": _usage(
                                event.completion_tokens, event.prompt_tokens, event.time_to_first_token_ms
                            ),
                            "kasalix": {
                                "time_to_first_token_ms": (
                                    round(event.time_to_first_token_ms, 2)
                                    if event.time_to_first_token_ms
                                    else None
                                ),
                                "total_ms": round(event.total_ms, 2),
                                "tokens_per_second": round(event.tokens_per_second, 3),
                                "prompt_tokens_per_second": (
                                    round(event.prompt_tokens_per_second, 3)
                                    if event.prompt_tokens_per_second
                                    else None
                                ),
                                "reasoning": event.reasoning_full,
                                "backend": engine.backend_info().get("kind"),
                            },
                        }
                    )
                else:
                    delta = (
                        {"content": event.text}
                        if event.text
                        else {"reasoning_content": event.reasoning}
                    )
                    yield await _sse(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                    )
            yield b"data: [DONE]\n\n"
        except ProviderError as exc:
            # The response has already begun, so the failure is reported as a
            # final SSE frame rather than an HTTP status.
            yield await _sse({"error": {"message": str(exc), "type": "provider_error"}})
            yield b"data: [DONE]\n\n"

    @app.get("/")
    async def root() -> dict[str, Any]:
        return {
            "engine": "kasalix-ai-engine",
            "version": "0.1.0",
            "docs": "/docs",
            "endpoints": ["/health", "/metrics", "/v1/models", "/v1/load", "/v1/chat/completions"],
            "backend": backend_mod.detect(SETTINGS.gpu_layers).summary(),
        }

    return app


app = create_app()


def _run() -> None:  # pragma: no cover - console entry helper
    from .cli import main

    main(["serve"])


if __name__ == "__main__":  # pragma: no cover
    _run()


__all__ = ["create_app", "app"]