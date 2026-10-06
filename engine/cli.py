"""Command line interface for the Kasalix AI Engine.

`kasalix-engine info` is the command that matters most for the project's goal:
it prints which compute device the engine would actually use, and it is honest
about falling back to CPU. Nothing else in the codebase is allowed to assume a
GPU, and this is where that assumption gets checked.

Commands:
  info     Show paths, settings, detected backend, and available models.
  models   List models resolvable from Ollama's store or ./models.
  load     Start a server for a model and report the resolved weights.
  ask      Run one prompt end to end without starting the HTTP API.
  serve    Run the OpenAI-compatible HTTP API.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from . import backend as backend_mod
from .config import PATHS, SETTINGS, llama_server_exe
from .providers.base import GenerationParams, ProviderError
from .registry import ModelNotFoundError, list_models, resolve
from .runtime import LLM


def _print(data: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2))
    else:
        print(data)


def cmd_info(args: argparse.Namespace) -> int:
    """Report configuration and the detected backend."""
    info = backend_mod.detect(SETTINGS.gpu_layers)

    if args.json:
        payload = {
            "engine": "kasalix-ai-engine",
            "version": "0.1.0",
            "backend": info.as_dict(),
            "llama_server": str(llama_server_exe()),
            "llama_server_present": llama_server_exe().is_file(),
            "settings": {
                "context_size": SETTINGS.context_size,
                "gpu_layers": SETTINGS.gpu_layers,
                "threads": SETTINGS.threads or "auto",
                "requested_backend": SETTINGS.backend,
                "host": SETTINGS.host,
                "port": SETTINGS.port,
                "default_model": SETTINGS.default_model,
            },
            "paths": PATHS.as_dict(),
            "models": [m.id for m in list_models()],
        }
        _print(payload, True)
        return 0

    print("Kasalix AI Engine 0.1.0")
    print(f"  backend        {info.summary()}")
    if info.error:
        print(f"  warning        {info.error}")
    for device in info.devices:
        free = f", {device.free_mib} MiB free" if device.free_mib else ""
        print(f"  device         {device.name}: {device.description} ({device.total_mib} MiB{free})")
    print(f"  llama-server   {llama_server_exe()}")
    print(f"  binaries       {'present' if llama_server_exe().is_file() else 'MISSING - run scripts/setup_windows.ps1'}")
    print(f"  context size   {SETTINGS.context_size}")
    print(f"  gpu layers     {info.gpu_layers}")
    print(f"  threads        {SETTINGS.threads or 'auto'}")
    print(f"  default model  {SETTINGS.default_model}")
    print("  paths")
    for key, value in PATHS.as_dict().items():
        print(f"    {key:<12} {value}")

    models = list_models()
    print(f"  models         {len(models)} resolvable")
    for entry in models:
        print(f"    {entry.id:<38} {entry.source:<7} {entry.path}")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    entries = [
        {"id": e.id, "path": e.path, "source": e.source, "digest": e.digest, "size_bytes": e.size_bytes}
        for e in list_models()
    ]
    if args.json:
        _print(entries, True)
        return 0
    if not entries:
        print("No models found. Pull one with `ollama pull qwen3:1.7b` or place a .gguf in models/.")
        return 1
    for entry in entries:
        size_gb = (entry["size_bytes"] or 0) / 1e9
        print(f"{entry['id']:<38} {entry['source']:<7} {size_gb:6.2f} GB  {entry['digest'] or '-'}")
    return 0


def cmd_load(args: argparse.Namespace) -> int:
    """Load a model and report the exact weights and device in use."""
    try:
        resolved = resolve(args.model)
    except ModelNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    async def _run() -> int:
        llm = LLM(args.model)
        try:
            await llm.warm()
        except ProviderError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        try:
            info = llm.backend_info()
            payload = {
                "model": llm.model_name,
                "gguf_path": str(resolved.gguf_path),
                "weights_digest": resolved.digest,
                "weights_source": resolved.source,
                "backend": info,
                "stats": llm.stats.as_dict(),
            }
            if args.json:
                _print(payload, True)
            else:
                print(f"model          {llm.model_name}")
                print(f"weights        {resolved.gguf_path}")
                print(f"digest         {resolved.digest}")
                print(f"source         {resolved.source}")
                print(f"backend        {info.get('kind')}")
                gpu = info.get("gpu")
                if gpu:
                    print(f"device         {gpu['name']}: {gpu['description']}")
                print(f"gpu layers     {info.get('gpu_layers')}")
                print(f"load ms        {info.get('load_ms')}")
                for line in info.get("offload_evidence", [])[-4:]:
                    print(f"  log> {line}")
            return 0
        finally:
            await llm.unload()

    return asyncio.run(_run())


def cmd_ask(args: argparse.Namespace) -> int:
    """One-shot generation against the engine, without the HTTP server."""

    async def _run() -> int:
        llm = LLM(args.model)
        try:
            await llm.warm()
            params = GenerationParams(temperature=args.temperature, max_tokens=args.max_tokens)
            if args.stream:
                async for event in llm.stream(args.prompt, params):
                    if event.done:
                        if args.json:
                            _print(event.as_dict(), True)
                        else:
                            print()
                            print(
                                f"\n[{event.completion_tokens} tokens | "
                                f"{event.tokens_per_second:.2f} tok/s | "
                                f"TTFT {event.time_to_first_token_ms or 0:.0f} ms | "
                                f"{event.total_ms:.0f} ms total | "
                                f"backend {llm.backend_info().get('kind')}]"
                            )
                    else:
                        print(event.text, end="", flush=True)
                return 0
            generation = await llm.chat(args.prompt, params)
            if args.json:
                _print(generation.as_dict(), True)
            else:
                print(generation.text)
                print(
                    f"\n[{generation.completion_tokens} tokens | "
                    f"{generation.tokens_per_second:.2f} tok/s | "
                    f"TTFT {generation.time_to_first_token_ms or 0:.0f} ms | "
                    f"{generation.total_ms:.0f} ms total | "
                    f"backend {llm.backend_info().get('kind')}]"
                )
            return 0
        except ProviderError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        finally:
            await llm.unload()

    return asyncio.run(_run())


def cmd_serve(args: argparse.Namespace) -> int:
    """Run the OpenAI-compatible HTTP API."""
    import uvicorn

    from .api import create_app

    llm = LLM(args.model)
    info = backend_mod.detect(SETTINGS.gpu_layers)
    print(f"backend: {info.summary()}", file=sys.stderr)

    app = create_app(llm, warm_on_start=not args.no_warm)

    async def _main() -> None:
        if not args.no_warm:
            try:
                await llm.warm()
            except (ProviderError, ModelNotFoundError) as exc:
                # Keep serving so /health can report the failure over HTTP.
                print(f"warning: could not warm model: {exc}", file=sys.stderr)
        config = uvicorn.Config(app, host=args.host, port=args.port, log_level=args.log_level)
        server = uvicorn.Server(config)
        try:
            await server.serve()
        finally:
            await llm.unload()

    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        print("\nshutting down", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kasalix-engine", description="Kasalix AI Engine V1")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="show paths, settings, detected backend").set_defaults(func=cmd_info)
    sub.add_parser("models", help="list resolvable models").set_defaults(func=cmd_models)

    load = sub.add_parser("load", help="load a model and report weights + device")
    load.add_argument("model", nargs="?", default=SETTINGS.default_model)
    load.set_defaults(func=cmd_load)

    ask = sub.add_parser("ask", help="run one prompt end to end")
    ask.add_argument("prompt")
    ask.add_argument("--model", default=SETTINGS.default_model)
    ask.add_argument("--max-tokens", type=int, default=128)
    ask.add_argument("--temperature", type=float, default=0.8)
    ask.add_argument("--stream", action="store_true")
    ask.set_defaults(func=cmd_ask)

    serve = sub.add_parser("serve", help="run the OpenAI-compatible API")
    serve.add_argument("--host", default=SETTINGS.host)
    serve.add_argument("--port", type=int, default=SETTINGS.port)
    serve.add_argument("--model", default=SETTINGS.default_model)
    serve.add_argument("--no-warm", action="store_true", help="do not preload the model at startup")
    serve.add_argument("--log-level", default="info")
    serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())