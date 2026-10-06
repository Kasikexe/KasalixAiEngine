"""Benchmark orchestrator: our engine versus Ollama, on identical weights.

Three properties this file exists to guarantee.

*Symmetry.* Both engines are exercised through `Provider.stream()`. Neither gets
measurement the other lacks, and both run the same prompt suite in the same
order with the same sampling parameters.

*Honesty about hardware.* Neither engine is trusted to describe its own
acceleration. Ollama's backend is read from the PROCESSOR column of `ollama ps`
and ours from the device lines in the running llama-server's log. Whatever those
say is what the report prints, including when it is unflattering — an engine
silently falling back to CPU is a finding, not something to hide.

*Honesty about compatibility.* Every model is probed by actually loading it.
A model that fails to load is recorded as incompatible with the reason, not
skipped and not assumed.

Cold runs pay the full model-load cost; warm runs reuse a resident model. Three
repetitions are aggregated by median, with the full range kept so an unstable
engine cannot hide behind a good average.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench import quality as quality_mod  # noqa: E402
from bench.metrics import RequestMetrics, measure_stream, median, summarise  # noqa: E402
from engine.providers.base import GenerationParams  # noqa: E402
from engine.providers.llamacpp import LlamaCppProvider  # noqa: E402
from engine.providers.ollama import OllamaProvider, probe as ollama_probe  # noqa: E402
from engine.registry import ModelNotFoundError, list_models, resolve  # noqa: E402

DEFAULT_PROMPTS = REPO_ROOT / "bench" / "prompts.yaml"


@dataclass
class ModelCompatibility:
    """Whether a model actually loads in an engine, and why not when it does not."""

    model: str
    engine: str
    compatible: bool
    gguf_path: str | None = None
    digest: str | None = None
    load_ms: float | None = None
    error: str | None = None
    backend: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "engine": self.engine,
            "compatible": self.compatible,
            "gguf_path": self.gguf_path,
            "digest": self.digest,
            "load_ms": round(self.load_ms, 1) if self.load_ms else None,
            "error": self.error,
            "backend": self.backend,
        }


@dataclass
class EngineReport:
    """Everything measured for one engine on one model."""

    engine: str
    model: str
    backend: dict[str, Any] = field(default_factory=dict)
    cold_start_ms: float | None = None
    """Time to serve the first request from a cold start, including model load."""

    speed: dict[str, Any] = field(default_factory=dict)
    """Per-mode latency/throughput medians: `warm` and `cold`."""

    quality: dict[str, Any] = field(default_factory=dict)
    prompt_results: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "model": self.model,
            "backend": self.backend,
            "cold_start_ms": round(self.cold_start_ms, 1) if self.cold_start_ms else None,
            "speed": self.speed,
            "quality": self.quality,
            "prompt_results": self.prompt_results,
            "error": self.error,
        }


def describe_system() -> dict[str, Any]:
    """Host facts worth recording next to any performance number."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    try:
        import psutil

        memory = psutil.virtual_memory()
        info["ram_total_gb"] = round(memory.total / 1e9, 1)
    except Exception:  # noqa: BLE001 - optional detail only
        info["ram_total_gb"] = None

    try:
        proc = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=20)
        info["ollama_version"] = proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        info["ollama_version"] = None
    return info


# ------------------------------------------------------------------- compatibility


async def probe_kasalix(model: str) -> ModelCompatibility:
    """Try to load a model in our engine and record the outcome."""
    try:
        resolved = resolve(model)
    except ModelNotFoundError as exc:
        return ModelCompatibility(model=model, engine="kasalix", compatible=False, error=str(exc))

    provider = LlamaCppProvider(model, context_size=2048)
    started = time.perf_counter()
    try:
        await provider.load()
    except Exception as exc:  # noqa: BLE001 - incompatibility is the finding
        message = str(exc)
        # Keep only the causal line; the log tail can be long.
        cause = next(
            (line for line in message.splitlines() if "error" in line.lower() and "load" in line.lower()),
            message.splitlines()[-1] if message else type(exc).__name__,
        )
        return ModelCompatibility(
            model=model,
            engine="kasalix",
            compatible=False,
            gguf_path=str(resolved.gguf_path),
            digest=resolved.digest,
            load_ms=(time.perf_counter() - started) * 1000,
            error=cause.strip(),
        )

    try:
        return ModelCompatibility(
            model=model,
            engine="kasalix",
            compatible=True,
            gguf_path=str(resolved.gguf_path),
            digest=resolved.digest,
            load_ms=provider.load_ms or (time.perf_counter() - started) * 1000,
            backend=provider.backend_info(),
        )
    finally:
        await provider.unload()


async def probe_ollama(model: str) -> ModelCompatibility:
    """Check that Ollama has the model and can produce one token."""
    provider = OllamaProvider(model, keep_alive="1m")
    started = time.perf_counter()
    try:
        await provider.load()
        if not await provider.is_ready():
            return ModelCompatibility(
                model=model, engine="ollama", compatible=False, error="model not present in Ollama"
            )
        await provider.unload()  # release the keep-alive from load()
        # A single tiny request proves the model can actually run, not just be listed.
        params = GenerationParams(max_tokens=4, temperature=0.0)
        chunks = 0
        async for chunk in provider.stream(_hello_message(), params):
            chunks += 1
        return ModelCompatibility(
            model=model,
            engine="ollama",
            compatible=chunks > 0,
            load_ms=(time.perf_counter() - started) * 1000,
            error=None if chunks else "no tokens returned",
        )
    except Exception as exc:  # noqa: BLE001
        return ModelCompatibility(
            model=model,
            engine="ollama",
            compatible=False,
            load_ms=(time.perf_counter() - started) * 1000,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        await provider.unload()


def _hello_message():
    from engine.providers.base import ChatMessage

    return ChatMessage(role="user", content="hi")


# ----------------------------------------------------------------------- engines


async def run_engine(
    engine: str,
    model: str,
    suite: list[dict[str, Any]],
    *,
    repetitions: int,
    max_tokens: int,
    temperature: float,
    run_quality: bool,
) -> EngineReport:
    """Benchmark one engine on one model: cold start, warm runs, quality pass."""
    report = EngineReport(engine=engine, model=model)

    if engine == "kasalix":
        provider: Any = LlamaCppProvider(model, context_size=2048)
    else:
        provider = OllamaProvider(model, keep_alive="30m")

    params = GenerationParams(
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_tokens,
        # Disabled on BOTH sides. Qwen3-style models otherwise emit a reasoning
        # block that dominates the token count on one engine and not the other,
        # which would make the comparison meaningless.
        enable_thinking=False,
    )

    # Ollama serves from a long-lived daemon that is not our child, so its model
    # memory would be invisible to a plain process-tree measurement. Both sides
    # must count their serving processes or the RSS comparison is meaningless.
    footprint_names: tuple[str, ...] = ("ollama",) if engine == "ollama" else ()

    try:
        # ---- cold start: full model load, then one timed request -----------
        # Every repetition starts from no resident model (unload first), so the
        # reported median is of genuinely independent cold starts, matching the
        # warm repetitions rather than being a single sample.
        cold_runs: list[RequestMetrics] = []
        cold_starts_ms: list[float] = []
        for _ in range(repetitions):
            await provider.unload()
            cold_started = time.perf_counter()
            await provider.load()
            load_done = time.perf_counter()

            metrics, _text, _reasoning = await measure_stream(
                provider,
                suite[0]["prompt"],
                params,
                engine=engine,
                model=model,
                prompt_id=f"{suite[0]['id']}:cold",
                mode="cold",
                backend=provider.backend_info(),
                extra_process_names=footprint_names,
            )
            cold_starts_ms.append((load_done - cold_started) * 1000 + metrics.total_ms)
            cold_runs.append(metrics)
        report.cold_start_ms = median(cold_starts_ms)

        # ---- warm runs: repeated requests, median of the repetitions --------
        warm_runs: list[RequestMetrics] = []
        for _ in range(repetitions):
            for entry in suite:
                metrics, answer, thought = await measure_stream(
                    provider,
                    entry["prompt"],
                    params,
                    engine=engine,
                    model=model,
                    prompt_id=entry["id"],
                    mode="warm",
                    backend=provider.backend_info() if entry is suite[0] else {},
                    extra_process_names=footprint_names,
                )
                warm_runs.append(metrics)
                if run_quality:
                    result = quality_mod.score(entry, answer, thought, engine, model, metrics)
                    report.prompt_results.append(result.as_dict())

        report.backend = provider.backend_info()
        report.speed = {
            "warm": summarise(warm_runs),
            "cold": summarise(cold_runs),
            "total_requests": len(warm_runs) + len(cold_runs),
            "errors": sum(1 for r in warm_runs + cold_runs if r.error),
        }

        if run_quality and report.prompt_results:
            weights = {entry["id"]: entry.get("weight", 1) for entry in suite}
            results = [quality_mod.QualityResult(**r) for r in report.prompt_results]
            report.quality = quality_mod.summarise(results, weights).as_dict()

    except Exception as exc:  # noqa: BLE001 - reported, not hidden
        report.error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            await provider.unload()
        except Exception:  # noqa: BLE001 - teardown must not mask the real result
            pass

    return report


# -------------------------------------------------------------------- driver


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run the full comparison and write the artefacts."""
    suite = quality_mod.load_suite(args.prompts)
    engines = args.engines.split(",") if args.engines else ["kasalix", "ollama"]
    models = args.models.split(",") if args.models else [args.model]
    params_text = ", ".join(f"{e['id']}({e['category']})" for e in suite)

    started_at = time.time()
    output_dir = Path(args.output) if args.output else REPO_ROOT / "results" / datetime.now().strftime(
        "%Y%m%d-%H%M%S"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"KasalixAiEngine benchmark")
    print(f"  prompts   {len(suite)}: {params_text}")
    print(f"  engines   {', '.join(engines)}")
    print(f"  models    {', '.join(models)}")
    print(f"  repeats   {args.repeats} (median reported)")
    print(f"  output    {output_dir}")
    print()

    ollama_status = await ollama_probe()
    print(f"  ollama available: {ollama_status['available']} {ollama_status.get('version') or ollama_status.get('reason', '')}")

    # ---- compatibility probe: every model is actually loaded ----------------
    # By default this covers the whole registry, not just the models being
    # benchmarked: compatibility is a measured result to report, never a
    # hardcoded skip list. `--probe-models benchmark` narrows it for quick runs.
    if args.probe_models == "all":
        probe_targets = list(dict.fromkeys([m.id for m in list_models()] + models))
    else:
        probe_targets = list(models)
    compatibility: list[ModelCompatibility] = []
    for model in probe_targets:
        for engine in engines:
            if engine == "ollama" and not ollama_status["available"]:
                continue
            probe_fn = probe_kasalix if engine == "kasalix" else probe_ollama
            print(f"  probing {model:<34} on {engine:<8} ...", end="", flush=True)
            entry = await probe_fn(model)
            compatibility.append(entry)
            verdict = "OK" if entry.compatible else "INCOMPATIBLE"
            print(f" {verdict}" + (f" ({entry.error[:90]})" if entry.error else ""))
    print()

    payload: dict[str, Any] = {
        "meta": {
            "system": describe_system(),
            "engines": engines,
            "models": models,
            "repetitions": args.repeats,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "prompt_count": len(suite),
            "prompt_ids": [entry["id"] for entry in suite],
            "probe_models": probe_targets,
            "thinking_disabled": True,
            "duration_s": None,
            "note": (
                "Both engines ran the same prompts on the same GGUF weights "
                "(read from Ollama's own blob store) with reasoning disabled."
            ),
        },
        "ollama_status": ollama_status,
        "compatibility": [entry.as_dict() for entry in compatibility],
        "results": [],
    }

    # ---- benchmark only what actually loads ---------------------------------
    for model in models:
        for engine in engines:
            matching = [c for c in compatibility if c.model == model and c.engine == engine]
            if matching and not matching[0].compatible:
                payload["results"].append(
                    EngineReport(
                        engine=engine,
                        model=model,
                        error=f"incompatible: {matching[0].error}",
                    ).as_dict()
                )
                continue
            if engine == "ollama" and not ollama_status["available"]:
                continue

            print(f"  benchmarking {model} on {engine} ...", flush=True)
            report = await run_engine(
                engine,
                model,
                suite,
                repetitions=args.repeats,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                run_quality=not args.no_quality,
            )
            payload["results"].append(report.as_dict())
            warm = report.speed.get("warm", {})
            decode = (warm.get("decode_tokens_per_second") or {}).get("median")
            ttft = (warm.get("ttft_ms") or {}).get("median")
            quality = report.quality or {}
            print(
                f"    decode {decode or float('nan'):.1f} tok/s | ttft {ttft or float('nan'):.0f} ms"
                f" | quality {quality.get('passed','?')}/{quality.get('scored','?')}"
                f" | backend {report.backend.get('kind')}"
            )
            if report.error:
                print(f"    error: {report.error}")

    payload["meta"]["duration_s"] = round(time.time() - started_at, 1)

    from bench.report import write_reports

    written = write_reports(payload, output_dir)
    payload["meta"]["artifacts"] = [
        str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p) for p in written
    ]

    (output_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print()
    for path in written:
        print(f"  wrote {path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark KasalixAiEngine against Ollama")
    parser.add_argument("--model", default="qwen3:1.7b")
    parser.add_argument("--models", default="", help="comma-separated models (overrides --model)")
    parser.add_argument("--engines", default="kasalix,ollama")
    parser.add_argument(
        "--probe-models",
        default="all",
        choices=("all", "benchmark"),
        help="probe every registry model for loadability, or only those benchmarked",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    parser.add_argument("--output", default="")
    parser.add_argument("--no-quality", action="store_true", help="skip the quality suite")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    asyncio.run(run_benchmark(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())