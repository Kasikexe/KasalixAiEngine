# Benchmarking (1.0.0)

Two tools, both committed and runnable offline once Ollama and the model file are present:

| Tool | Purpose | Output |
|---|---|---|
| `tools/benchmark.py` | speed comparison against Ollama on the identical GGUF file | `results/<stamp>/raw.json`, `runs.csv`, `summary.json`, `summary.md` |
| `tools/parity_check.py` | greedy-output comparison against the same weights in Ollama | `results/<stamp>-parity/parity.json` |

## Fairness rules the harness enforces

1. **Same weights.** Both runtimes read the same file, and the report records its SHA-256.
2. **Same hardware, both CPU.** Ollama is launched with `num_gpu: 0`; the engine has no GPU path.
3. **Same prompt text and tokenization.** Both get the same ChatML prompt with no system message,
   and the report prints each runtime's prompt token count. All four suite cases matched
   (16/16, 17/17, 14/14, 233/233).
4. **Same greedy decoding** (`temperature 0`, `seed 0` on Ollama; argmax in the engine) and the same
   `max_new_tokens` per case.
5. **No cached prompt prefix.** Ollama is unloaded (`keep_alive: 0`) before every measured request;
   otherwise it reuses llama.cpp's prompt cache and reports absurd prompt speeds (measured: 144
   tokens in 3 ms on a repeated prompt vs. 68 ms on a first use). The engine never caches a prompt.
6. **Warm-ups first, order alternated.** 1 warm-up run, then measured runs in alternating
   engine/ollama order to reduce order bias.
7. **Cold load measured separately** after the suite.

Commands:

```bash
python tools/benchmark.py \
  --engine build/strict/kasalix-engine.exe \
  --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --ollama-model local/smollm2:q8 --runs 3 --warmups 1

python tools/parity_check.py \
  --engine build/strict/kasalix-engine.exe \
  --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --ollama-model local/smollm2:q8 --max-new-tokens 32
```

## Results — 2026-10-17, `results/20261017-102702` (canonical)

Environment: Windows 10/11 (10.0.26200), AMD64 Family 25 (16 threads), 31.1 GB RAM,
AMD Radeon RX 7800 XT present but unused (both runtimes CPU), engine commit
`41f9d01` (dirty tree, binary SHA-256 recorded in `raw.json`), Ollama 0.40.5, model
`SmolLM2-135M-Instruct-Q8_0.gguf` SHA-256
`5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`.

| Case | Max tokens | Runtime | TTFT ms (median) | Prompt tok/s | Generation tok/s | Total ms | Load ms | Memory MB |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| short-short | 16 | engine | 102.61 | 155.98 | 9.21 | 1734 | 65.03 | 196.2 |
| short-short | 16 | ollama | 277.17 | 1754.77 | 312.63 | 327 | 268.05 | 361.9 |
| long-short | 24 | engine | 985.18 | 236.51 | 0.97 | 20556 | 66.02 | 196.2 |
| long-short | 24 | ollama | 379.71 | 2127.39 | 294.32 | 451 | 270.18 | 361.9 |
| short-long | 64 | engine | 106.70 | 159.36 | 4.71 | 13482 | 68.16 | 196.2 |
| short-long | 64 | ollama | 280.52 | 1641.88 | 315.62 | 482 | 270.16 | 361.9 |
| repeat | 8 | engine | 96.99 | 144.39 | 10.95 | 732 | 68.45 | 196.2 |
| repeat | 8 | ollama | 277.58 | 1593.63 | 311.80 | 303 | 269.00 | 361.9 |

Cold load: engine 72.55 ms load / 106.90 ms to first token; Ollama 270.50 ms / 280.18 ms.

A second run, `results/20261017-093510`, produced before a whitespace-only `clang-format` pass of
the same sources, agrees within noise (short-short engine 9.19 vs 9.21 generation tok/s,
long-short 1.03 vs 0.97), which is the spread to expect from 3 measured runs on a shared desktop.

## Reading the numbers honestly

- **The engine is much slower at decoding, and the reason is known.** It has no KV cache in 1.0.0
  (that is Version 5.0.0), so every generated token re-runs the whole sequence. Cost therefore grows
  with prompt length: ~9 tok/s at a 16-token prompt and ~1 tok/s at 233 tokens. Prompt processing is
  also ~11x slower than llama.cpp (156 vs 1755 tok/s) because the engine uses a naive FP32
  matrix-vector product with no BLAS and no kernel tuning.
- **Load time is a genuine engine win** (66-73 ms vs ~270 ms), but the engine is a
  one-process-per-request CLI, so every request pays it.
- **TTFT includes load time for both sides** in this setup (Ollama is unloaded per request so its
  prompt cache cannot be reused). For the short prompt the engine's TTFT minus load is ~38 ms and
  Ollama's is ~9 ms; for the 233-token prompt the engine's is ~920 ms.
- **Peak memory is not measured the same way.** The engine reports its own peak working set from the
  OS (`GetProcessMemoryInfo`); Ollama's number comes from `/api/ps` and includes its runner process.
  They are shown side by side but are not directly comparable.
- The comparison is **not directly equivalent in one respect**: the engine re-processes the whole
  prompt per token while Ollama/llama.cpp reuses a KV cache. This is stated rather than hidden, and
  the suite deliberately keeps both runtimes cold so neither benefits from caching.

## Parity — `results/20261017-102134-parity`

Greedy decoding, identical prompts, identical tokenization, 32 output tokens:

- `What is the capital of France?` — **exact match**
- `List three primary colors.` — **exact match**
- `Write a short paragraph about the ocean.` — first difference after byte 129 (both continuations
  coherent English)
- long-passage question — first difference after byte 99 (both continuations coherent English)

2/4 prompts matched token-for-token. The divergences are deterministic and reproducible, not random:
the engine accumulates Q8_0 blocks in float32 while llama.cpp quantizes activations to int8 and
accumulates in int32, so a near-tie in the argmax can flip after a few tokens. The roadmap does not
require bit-identical kernels, so this is reported as `DIFFERS` rather than passed silently. A prompt
whose very first token differed would indicate a correctness bug; it does not.

## What is not benchmarked yet

- GPU (no GPU backend in 1.0.0).
- Warm Ollama generation with its prompt cache enabled (excluded on purpose; would be an unfair
  comparison against a cache-free engine).
- Concurrency (no scheduler/batching until 7.0.0).
- Longer context and larger models (no KV cache until 5.0.0).

Re-run the suite after any performance change; 1.0.0 makes no performance claim beyond these
recorded numbers.
