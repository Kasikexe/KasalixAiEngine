#!/usr/bin/env python3
"""Compare Kasalix Engine text against the reference runtime (Ollama/llama.cpp).

Both runtimes are given the same prompt text, the same ChatML chat format and
greedy decoding, so identical logits must produce identical tokens. Any
divergence is a numerical difference, not a formatting difference.

Usage:
  python tools/parity_check.py \
      --engine build/strict/kasalix-engine.exe \
      --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
      --ollama-model local/smollm2:q8 \
      --max-new-tokens 32

Writes results/<timestamp>-parity/parity.json and prints a per-prompt summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLLAMA_URL = "http://127.0.0.1:11434"

PROMPTS = [
    "What is the capital of France?",
    "Write a short paragraph about the ocean.",
    "List three primary colors.",
    (
        "A transformer is a neural network architecture built around attention. "
        "Each layer projects its input into queries, keys and values.\n\n"
        "In one sentence, what is the passage about?"
    ),
]


def engine_completion(args: argparse.Namespace, prompt: str) -> dict:
    command = [
        args.engine,
        "run",
        "--model",
        args.model,
        "--prompt",
        prompt,
        "--chat",
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--threads",
        str(args.threads),
        "--json",
        "--quiet",
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, check=False, cwd=str(ROOT)
    )
    if completed.returncode != 0:
        return {"failure": True, "stderr": completed.stderr[-500:]}
    result = json.loads(completed.stdout)
    return {
        "failure": False,
        "text": result["output"],
        "prompt_tokens": result["prompt_tokens"],
        "generated_tokens": result["generated_tokens"],
        "finish_reason": result["finish_reason"],
    }


def ollama_completion(args: argparse.Namespace, prompt: str) -> dict:
    payload = json.dumps(
        {
            "model": args.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": args.max_new_tokens,
                "temperature": 0,
                "seed": 0,
                "num_gpu": 0,
                "num_ctx": 8192,
            },
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_URL + "/api/generate", payload, {"Content-Type": "application/json"}
    )
    try:
        result = json.load(urllib.request.urlopen(request, timeout=600))
    except (urllib.error.URLError, TimeoutError) as error:
        return {"failure": True, "error": str(error)}
    return {
        "failure": False,
        "text": result.get("response", ""),
        "prompt_tokens": result.get("prompt_eval_count", 0),
        "generated_tokens": result.get("eval_count", 0),
        "finish_reason": result.get("done_reason", ""),
    }


def first_difference(left: str, right: str) -> int | None:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return None if len(left) == len(right) else min(len(left), len(right))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ollama-model", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    args.engine = str(Path(args.engine).resolve())
    args.model = str(Path(args.model).resolve())
    threads = args.threads or (__import__("os").cpu_count() or 1)
    args.threads = threads

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = Path(args.output) if args.output else ROOT / "results" / f"{stamp}-parity"
    output.mkdir(parents=True, exist_ok=True)

    report = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "engine": args.engine,
        "engine_sha256": hashlib.sha256(Path(args.engine).read_bytes()).hexdigest(),
        "model": args.model,
        "ollama_model": args.ollama_model,
        "max_new_tokens": args.max_new_tokens,
        "threads": threads,
        "decoding": "greedy (temperature 0, seed 0, CPU only for both runtimes)",
        "interpretation": (
            "Greedy decoding is only token-identical while the two runtimes agree on "
            "the argmax logit at every step. The engine accumulates Q8_0 blocks in "
            "float32 while llama.cpp accumulates in int32, so a near-tie can flip "
            "after some tokens; the roadmap does not require bit-identical kernels. "
            "Coherent-but-different continuations are reported as DIFFERS rather than "
            "silently passed."
        ),
        "prompts": [],
    }

    matches = 0
    for prompt in PROMPTS:
        engine = engine_completion(args, prompt)
        reference = ollama_completion(args, prompt)
        entry = {"prompt": prompt, "engine": engine, "reference": reference}
        if engine.get("failure") or reference.get("failure"):
            entry["match"] = False
        else:
            entry["match"] = engine["text"] == reference["text"]
            entry["prompt_tokens_match"] = engine["prompt_tokens"] == reference["prompt_tokens"]
            entry["first_difference"] = first_difference(engine["text"], reference["text"])
            entry["engine_tokens"] = engine["generated_tokens"]
            entry["reference_tokens"] = reference["generated_tokens"]
            if entry["match"]:
                matches += 1
        report["prompts"].append(entry)
        status = "MATCH" if entry.get("match") else "DIFFERS"
        print(f"[{status}] {prompt[:60]!r}")
        if not entry.get("match") and not engine.get("failure") and not reference.get("failure"):
            difference = entry["first_difference"]
            print(f"          engine   : {engine['text']!r}")
            print(f"          reference: {reference['text']!r}")
            print(f"          first difference at byte {difference}")

    report["matching_prompts"] = matches
    report["total_prompts"] = len(PROMPTS)
    (output / "parity.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n{matches}/{len(PROMPTS)} prompts matched exactly; wrote {output/'parity.json'}")
    return 0 if matches == len(PROMPTS) else 1


if __name__ == "__main__":
    sys.exit(main())
