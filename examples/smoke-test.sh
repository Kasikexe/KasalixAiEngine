#!/usr/bin/env bash
# Smoke test for Kasalix Inference Engine 1.0.0.
#
# Exercises the native inference path end to end: inspect, raw completion,
# ChatML prompting with JSON metrics, and a malformed-model rejection check.
#
#   bash examples/smoke-test.sh [MODEL_GGUF] [ENGINE_BINARY]
#
# Defaults: models/SmolLM2-135M-Instruct-Q8_0.gguf and build/strict/kasalix-engine.exe
set -euo pipefail

MODEL="${1:-models/SmolLM2-135M-Instruct-Q8_0.gguf}"
ENGINE="${2:-build/strict/kasalix-engine.exe}"

if [[ ! -x "$ENGINE" && ! -f "$ENGINE" ]]; then
  echo "engine not found: $ENGINE" >&2
  echo "build it first: cmake --build build/strict" >&2
  exit 1
fi
if [[ ! -f "$MODEL" ]]; then
  echo "model not found: $MODEL" >&2
  echo "see README.md for the download command and expected SHA-256" >&2
  exit 1
fi

echo "== version"
"$ENGINE" version

echo "== inspect (what the engine really supports)"
"$ENGINE" inspect --model "$MODEL" --quiet

echo "== raw completion"
"$ENGINE" run --model "$MODEL" --prompt "The capital of France is" \
  --max-new-tokens 16 --threads 4

echo "== chat prompt with JSON metrics"
"$ENGINE" run --model "$MODEL" --prompt "What is a CPU?" --chat \
  --max-new-tokens 24 --threads 4 --json --quiet

echo "== unsupported setting is rejected, not ignored"
if "$ENGINE" run --model "$MODEL" --prompt "hi" --temperature 0.7 >/dev/null 2>&1; then
  echo "expected --temperature to be rejected in 1.0.0" >&2
  exit 1
fi
echo "rejected as expected"

echo "== smoke test passed"
