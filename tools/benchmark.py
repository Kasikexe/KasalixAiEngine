#!/usr/bin/env python3
"""Reproducible comparison: Kasalix Inference Engine vs Ollama.

Both runtimes use the same GGUF file and the same raw prompts. Ollama is forced to
CPU (`num_gpu: 0`) so the comparison is CPU against CPU; 1.0.0 has no GPU backend.

Usage:
  python tools/benchmark.py \
      --engine build/dev/kasalix-engine.exe \
      --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
      --ollama-model local/smollm2:q8 \
      --runs 3 --warmups 1

Writes results/<timestamp>/raw.json, runs.csv, summary.json and summary.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OLLAMA_URL = "http://127.0.0.1:11434"

# Both runtimes are asked to answer in the model's chat format. The engine's
# --chat flag builds ChatML without a synthesized system message, which matches
# what Ollama sends for this model (16 prompt tokens for the short prompt below).
CHAT_MODE_NOTE = (
    "Both runtimes used the model's ChatML chat format with no system message. "
    "Ollama was unloaded before every measured request so its prompt-prefix cache "
    "could not be reused; the engine is a one-process-per-request CLI that never "
    "caches a prompt."
)

LONG_PASSAGE = (
    "A transformer is a neural network architecture built around attention. Each layer "
    "projects its input into queries, keys and values, then mixes information between "
    "positions according to how well each query matches each key. Because attention has "
    "no inherent notion of order, positional information is injected separately, for "
    "example with rotary embeddings. Feed-forward layers follow attention in each block, "
    "normally with a gated activation such as SwiGLU. Residual connections and "
    "normalization keep gradients well behaved during training. Decoder-only transformers "
    "predict the next token at every position, which allows a single forward pass over a "
    "prompt to train the model on many predictions at once. At inference time the same "
    "operation is repeated one token at a time: the prompt is processed, a token is "
    "selected from the final logits, and the sequence grows. A key-value cache avoids "
    "recomputing earlier positions, at the cost of memory that grows with context length. "
    "Quantization reduces the memory and bandwidth required for the weight matrices by "
    "storing them with lower precision, while activations usually remain in floating point."
)

SUITE = [
    {
        "id": "short-short",
        "description": "Short prompt, short answer",
        "prompt": "What is the capital of France?",
        "max_new_tokens": 16,
    },
    {
        "id": "long-short",
        "description": "Long prompt, short answer",
        "prompt": LONG_PASSAGE + "\n\nIn one sentence, what is the passage about?",
        "max_new_tokens": 24,
    },
    {
        "id": "short-long",
        "description": "Short prompt, long answer",
        "prompt": "Write a short paragraph about the ocean.",
        "max_new_tokens": 64,
    },
    {
        "id": "repeat",
        "description": "Three consecutive short requests",
        "prompt": "Name one primary color.",
        "max_new_tokens": 8,
        "repeats": 3,
    },
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command_output(command: list[str]) -> str:
    try:
        return subprocess.run(
            command, capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError as error:
        return f"unavailable ({error})"


def total_ram_gb() -> float | None:
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return round(status.ullTotalPhys / (1024**3), 1)
    except Exception:
        return None


def ollama_request(path: str, payload: dict | None = None, timeout: float = 600.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_URL + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def ollama_stop(model: str) -> None:
    try:
        ollama_request("/api/generate", {"model": model, "keep_alive": 0})
    except (urllib.error.URLError, TimeoutError):
        pass
    time.sleep(1.0)


def run_engine(args: argparse.Namespace, case: dict) -> dict:
    command = [
        args.engine,
        "run",
        "--model",
        args.model,
        "--prompt",
        case["prompt"],
        "--chat",
        "--max-new-tokens",
        str(case["max_new_tokens"]),
        "--threads",
        str(args.threads or (os.cpu_count() or 1)),
        "--json",
        "--quiet",
    ]
    started = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    wall_ms = (time.perf_counter() - started) * 1000.0
    if completed.returncode != 0:
        return {
            "failure": True,
            "exit_code": completed.returncode,
            "stderr": completed.stderr[-2000:],
        }
    result = json.loads(completed.stdout)
    result["wall_ms"] = wall_ms
    result["failure"] = False
    return result


def run_ollama(args: argparse.Namespace, case: dict) -> dict:
    # Ollama reuses the cached prompt prefix across identical requests, which would
    # report prompt-processing speeds the engine cannot reach without a KV cache.
    # Unloading first clears that cache so both runtimes process the prompt afresh.
    ollama_stop(args.ollama_model)
    payload = {
        "model": args.ollama_model,
        "prompt": case["prompt"],
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "num_predict": case["max_new_tokens"],
            "temperature": 0,
            "seed": 0,
            "num_gpu": 0,
            "num_ctx": 8192,
        },
    }
    started = time.perf_counter()
    try:
        result = ollama_request("/api/generate", payload)
    except (urllib.error.URLError, TimeoutError) as error:
        return {"failure": True, "error": str(error)}
    wall_ms = (time.perf_counter() - started) * 1000.0
    return {
        "failure": False,
        "wall_ms": wall_ms,
        "response": result.get("response", ""),
        "done_reason": result.get("done_reason"),
        "prompt_tokens": result.get("prompt_eval_count", 0),
        "generated_tokens": result.get("eval_count", 0),
        "load_ms": result.get("load_duration", 0) / 1e6,
        "prompt_processing_ms": result.get("prompt_eval_duration", 0) / 1e6,
        "generation_ms": result.get("eval_duration", 0) / 1e6,
        "total_ms": result.get("total_duration", 0) / 1e6,
    }


def summarize(values: list[float]) -> dict:
    values = [value for value in values if value is not None]
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ollama-model", required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0, help="0 = hardware concurrency")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    # The engine rejects 0 (its CLI contract is 1..1024), so resolve "auto" here.
    if args.threads == 0:
        args.threads = os.cpu_count() or 1

    engine = Path(args.engine).resolve()
    model = Path(args.model).resolve()
    if not engine.exists():
        raise SystemExit(f"engine not found: {engine}")
    if not model.exists():
        raise SystemExit(f"model not found: {model}")
    # Use absolute paths for every subprocess call: Windows subprocess does not
    # resolve relative executables the same way the shell does.
    args.engine = str(engine)
    args.model = str(model)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = Path(args.output) if args.output else ROOT / "results" / stamp
    output.mkdir(parents=True, exist_ok=True)

    engine_info = json.loads(
        subprocess.run(
            [str(engine), "inspect", "--model", str(model), "--json", "--quiet"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )

    environment = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": __import__("os").cpu_count(),
        "ram_gb": total_ram_gb(),
        "gpu": command_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '; '",
            ]
        ),
        "engine": str(engine),
        "engine_binary_sha256": sha256(Path(engine)),
        "engine_version": command_output([str(engine), "version"]),
        "engine_build_commit": command_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "engine_working_tree_dirty": bool(
            command_output(["git", "-C", str(ROOT), "status", "--porcelain"])
        ),
        "ollama_version": command_output(["ollama", "--version"]),
        "model_file": model.name,
        "model_sha256": sha256(model),
        "model_bytes": model.stat().st_size,
        "ollama_model": args.ollama_model,
        "engine_model_info": engine_info,
        "runs_requested": args.runs,
        "warmups": args.warmups,
        "comparison_note": (
            "Both runtimes loaded the same GGUF file. Ollama was forced to CPU with "
            "num_gpu=0; the engine has no GPU backend in 1.0.0. The engine is a "
            "one-process-per-request CLI, so every measured engine request includes a "
            "cold model load. " + CHAT_MODE_NOTE
        ),
    }

    cases: list[dict] = []
    for case in SUITE:
        repeats = case.get("repeats", 1)
        engine_runs: list[dict] = []
        ollama_runs: list[dict] = []
        for repeat in range(repeats):
            entry = {
                "id": case["id"],
                "description": case["description"],
                "repeat": repeat,
                "max_new_tokens": case["max_new_tokens"],
                "prompt": case["prompt"],
                "prompt_tokens_reference": None,
                "engine": [],
                "ollama": [],
            }

            for warmup in range(args.warmups):
                result = run_engine(args, case)
                print(
                    f"  {case['id']} repeat {repeat + 1}/{repeats} engine warmup "
                    f"{warmup + 1}/{args.warmups}: "
                    f"{'failed' if result.get('failure') else str(result.get('generated_tokens')) + ' tokens'}",
                    flush=True,
                )
                result = run_ollama(args, case)
                print(
                    f"  {case['id']} repeat {repeat + 1}/{repeats} ollama warmup "
                    f"{warmup + 1}/{args.warmups}: "
                    f"{'failed' if result.get('failure') else str(result.get('generated_tokens')) + ' tokens'}",
                    flush=True,
                )

            for run in range(args.runs):
                # Alternate execution order to reduce order bias.
                order = ["engine", "ollama"] if run % 2 == 0 else ["ollama", "engine"]
                for runtime in order:
                    if runtime == "engine":
                        result = run_engine(args, case)
                        entry["engine"].append(result)
                    else:
                        result = run_ollama(args, case)
                        entry["ollama"].append(result)
                    print(
                        f"  {case['id']} repeat {repeat + 1}/{repeats} run {run + 1}/{args.runs} "
                        f"{runtime}: "
                        f"{'failed' if result.get('failure') else str(result.get('generated_tokens')) + ' tokens, ' + str(round(result.get('total_ms', 0), 1)) + ' ms'}",
                        flush=True,
                    )

            try:
                ollama_ps = ollama_request("/api/ps", None)
                entry["ollama_ps"] = ollama_ps.get("models", [])
            except (urllib.error.URLError, TimeoutError):
                entry["ollama_ps"] = []

            # Fairness check: identical prompt text must tokenize to the same
            # number of tokens in both runtimes.
            entry["prompt_tokens_engine"] = next(
                (r["prompt_tokens"] for r in entry["engine"] if not r.get("failure")), None
            )
            entry["prompt_tokens_ollama"] = next(
                (r.get("prompt_tokens") for r in entry["ollama"] if not r.get("failure")), None
            )
            entry["prompt_tokens_reference"] = entry["prompt_tokens_engine"]
            entry["tokenization_matches"] = (
                entry["prompt_tokens_engine"] is not None
                and entry["prompt_tokens_engine"] == entry["prompt_tokens_ollama"]
            )
            cases.append(entry)

    # Cold-load measurement: unload Ollama, then time the first request only.
    print("  cold-load comparison", flush=True)
    cold = {"engine": run_engine(args, SUITE[0])}
    ollama_stop(args.ollama_model)
    cold["ollama"] = run_ollama(args, SUITE[0])

    rows = []
    for case in cases:
        for runtime in ("engine", "ollama"):
            for run in case[runtime]:
                if run.get("failure"):
                    rows.append(
                        {
                            "case": case["id"],
                            "repeat": case["repeat"],
                            "runtime": runtime,
                            "ok": False,
                            "finish": "",
                            "prompt_tokens": "",
                            "generated_tokens": "",
                            "load_ms": "",
                            "ttft_ms": "",
                            "prompt_processing_ms": "",
                            "generation_ms": "",
                            "total_ms": "",
                            "generation_tps": "",
                            "peak_memory_mb": "",
                        }
                    )
                    continue
                if runtime == "engine":
                    timings = run["timings_ms"]
                    throughput = run["throughput"]
                    peak = run.get("peak_memory") or {}
                    rows.append(
                        {
                            "case": case["id"],
                            "repeat": case["repeat"],
                            "runtime": runtime,
                            "ok": True,
                            "finish": run["finish_reason"],
                            "prompt_tokens": run["prompt_tokens"],
                            "generated_tokens": run["generated_tokens"],
                            "load_ms": round(timings["model_load"], 3),
                            "ttft_ms": round(timings["time_to_first_token"], 3),
                            "prompt_processing_ms": round(timings["prompt_processing"], 3),
                            "generation_ms": round(timings["generation"], 3),
                            "total_ms": round(timings["total"], 3),
                            "generation_tps": round(
                                throughput["generation_tokens_per_second"], 3
                            ),
                            "peak_memory_mb": round(
                                peak.get("resident_bytes", 0) / (1024 * 1024), 1
                            ),
                        }
                    )
                else:
                    peak_size = 0
                    for model_entry in case.get("ollama_ps", []):
                        if model_entry.get("name") == args.ollama_model:
                            peak_size = model_entry.get("size", 0)
                    rows.append(
                        {
                            "case": case["id"],
                            "repeat": case["repeat"],
                            "runtime": runtime,
                            "ok": True,
                            "finish": run.get("done_reason", ""),
                            "prompt_tokens": run.get("prompt_tokens", 0),
                            "generated_tokens": run.get("generated_tokens", 0),
                            "load_ms": round(run.get("load_ms", 0), 3),
                            "ttft_ms": round(
                                run.get("load_ms", 0) + run.get("prompt_processing_ms", 0), 3
                            ),
                            "prompt_processing_ms": round(
                                run.get("prompt_processing_ms", 0), 3
                            ),
                            "generation_ms": round(run.get("generation_ms", 0), 3),
                            "total_ms": round(run.get("total_ms", 0), 3),
                            "generation_tps": round(
                                (run.get("generated_tokens", 0) - 1)
                                / (run.get("generation_ms", 0) / 1000.0)
                                if run.get("generation_ms", 0) > 0
                                and run.get("generated_tokens", 0) > 1
                                else 0.0,
                                3,
                            ),
                            "peak_memory_mb": round(peak_size / (1024 * 1024), 1),
                        }
                    )

    with (output / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    raw = {
        "environment": environment,
        "suite": SUITE,
        "cases": cases,
        "cold_load": cold,
    }
    (output / "raw.json").write_text(
        json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary: dict = {"environment": environment, "cases": {}}
    for case_id in sorted({case["id"] for case in cases}):
        case_rows = [row for row in rows if row["case"] == case_id]
        reference = next(c for c in cases if c["id"] == case_id)
        entry: dict = {
            "max_new_tokens": next(c["max_new_tokens"] for c in SUITE if c["id"] == case_id),
            "prompt_tokens_engine": reference.get("prompt_tokens_engine"),
            "prompt_tokens_ollama": reference.get("prompt_tokens_ollama"),
            "tokenization_matches": reference.get("tokenization_matches"),
        }
        for runtime in ("engine", "ollama"):
            runtime_rows = [row for row in case_rows if row["runtime"] == runtime and row["ok"]]
            entry[runtime] = {
                "runs": len(runtime_rows),
                "failures": len([row for row in case_rows if row["runtime"] == runtime]) - len(runtime_rows),
                "ttft_ms": summarize([float(row["ttft_ms"]) for row in runtime_rows]),
                "prompt_tokens_per_second": summarize(
                    [
                        (row["prompt_tokens"] / (row["prompt_processing_ms"] / 1000.0))
                        for row in runtime_rows
                        if float(row["prompt_processing_ms"]) > 0
                    ]
                ),
                "generation_tokens_per_second": summarize(
                    [float(row["generation_tps"]) for row in runtime_rows]
                ),
                "total_ms": summarize([float(row["total_ms"]) for row in runtime_rows]),
                "model_load_ms": summarize([float(row["load_ms"]) for row in runtime_rows]),
                "peak_memory_mb": summarize(
                    [float(row["peak_memory_mb"]) for row in runtime_rows if row["peak_memory_mb"]]
                ),
                "prompt_tokens": [int(row["prompt_tokens"]) for row in runtime_rows],
                "generated_tokens": [int(row["generated_tokens"]) for row in runtime_rows],
            }
        summary["cases"][case_id] = entry

    summary["cold_load"] = cold
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    def cell(value: dict, key: str, digits: int = 2) -> str:
        if key not in value or value[key].get("count", 0) == 0:
            return "n/a"
        return f"{value[key]['median']:.{digits}f}"

    lines = [
        "# Kasalix Inference Engine 1.0.0 vs Ollama",
        "",
        f"- Date: {environment['date_utc']}",
        f"- Platform: {environment['platform']}",
        f"- CPU: {environment['processor']} ({environment['cpu_count']} threads)",
        f"- RAM: {environment['ram_gb']} GB",
        f"- GPU: {environment['gpu']} (unused; both runtimes on CPU)",
        f"- Engine: {environment['engine_version']} commit {environment['engine_build_commit'][:12]}"
        f"{' (dirty tree)' if environment['engine_working_tree_dirty'] else ''}",
        f"- Ollama: {environment['ollama_version']}",
        f"- Model: {environment['model_file']} (SHA-256 {environment['model_sha256']})",
        f"- Ollama model tag: {environment['ollama_model']} (same GGUF file)",
        f"- Warm-ups: {environment['warmups']}, measured runs: {environment['runs_requested']} per case",
        "",
        "> " + environment["comparison_note"],
        "",
        "| Case | Max tokens | Runtime | TTFT ms (median) | Prompt tok/s | Generation tok/s | Total ms | Load ms | Memory MB |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case_id, entry in summary["cases"].items():
        for runtime in ("engine", "ollama"):
            data = entry[runtime]
            lines.append(
                f"| {case_id} | {entry['max_new_tokens']} | {runtime} | "
                f"{cell(data, 'ttft_ms')} | {cell(data, 'prompt_tokens_per_second')} | "
                f"{cell(data, 'generation_tokens_per_second')} | {cell(data, 'total_ms', 0)} | "
                f"{cell(data, 'model_load_ms')} | {cell(data, 'peak_memory_mb', 1)} |"
            )
    lines += [
        "",
        "## Input tokenization",
        "",
        "Same prompt text, tokenized independently by each runtime.",
        "",
        "| Case | Engine prompt tokens | Ollama prompt tokens | Match |",
        "|---|---:|---:|:---:|",
    ]
    for case_id, entry in summary["cases"].items():
        lines.append(
            f"| {case_id} | {entry.get('prompt_tokens_engine')} | "
            f"{entry.get('prompt_tokens_ollama')} | "
            f"{'yes' if entry.get('tokenization_matches') else 'no'} |"
        )
    lines += [
        "",
        "## Cold load",
        "",
        "| Runtime | Load ms | TTFT ms |",
        "|---|---:|---:|",
    ]
    for runtime in ("engine", "ollama"):
        data = cold[runtime]
        if data.get("failure"):
            lines.append(f"| {runtime} | failed | n/a |")
        elif runtime == "engine":
            lines.append(
                f"| engine | {data['timings_ms']['model_load']:.2f} | "
                f"{data['timings_ms']['time_to_first_token']:.2f} |"
            )
        else:
            lines.append(
                f"| ollama | {data['load_ms']:.2f} | "
                f"{data['load_ms'] + data['prompt_processing_ms']:.2f} |"
            )
    lines += [
        "",
        "## Notes",
        "",
        "- The engine is a CLI: every measured request is a cold process start, and the",
        "  reported load time is part of that request. Ollama is unloaded before every",
        "  measured request, so it also reloads the model; neither side benefits from a",
        "  cached prompt prefix. Warm Ollama numbers are therefore not shown here.",
        "- Engine `peak memory` is the OS peak working set of the process",
        "  (`GetProcessMemoryInfo`). Ollama memory is the size reported by `/api/ps`,",
        "  which is a different measurement and is not directly comparable.",
        "- Prompt tokens/s is prompt_eval_count divided by prompt processing time.",
        "  Generation tokens/s counts tokens after the first (TTFT) token.",
        "- Ollama runs with `num_gpu: 0`, `temperature: 0`, `seed: 0`, `num_ctx: 8192`.",
        "  The engine is greedy (temperature 0 equivalent) with no KV cache in 1.0.0.",
        "",
    ]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {output/'raw.json'}, {output/'runs.csv'}, {output/'summary.json'}, {output/'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
