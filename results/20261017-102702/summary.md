# Kasalix Inference Engine 1.0.0 vs Ollama

- Date: 2026-10-17T08:27:02.873067+00:00
- Platform: Windows-10-10.0.26200-SP0
- CPU: AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD (16 threads)
- RAM: 31.1 GB
- GPU: AMD Radeon(TM) Graphics; AMD Radeon RX 7800 XT (unused; both runtimes on CPU)
- Engine: kasalix-engine 1.0.0 commit 41f9d01bc632 (dirty tree)
- Ollama: ollama version is 0.40.5
- Model: SmolLM2-135M-Instruct-Q8_0.gguf (SHA-256 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83)
- Ollama model tag: local/smollm2:q8 (same GGUF file)
- Warm-ups: 1, measured runs: 3 per case

> Both runtimes loaded the same GGUF file. Ollama was forced to CPU with num_gpu=0; the engine has no GPU backend in 1.0.0. The engine is a one-process-per-request CLI, so every measured engine request includes a cold model load. Both runtimes used the model's ChatML chat format with no system message. Ollama was unloaded before every measured request so its prompt-prefix cache could not be reused; the engine is a one-process-per-request CLI that never caches a prompt.

| Case | Max tokens | Runtime | TTFT ms (median) | Prompt tok/s | Generation tok/s | Total ms | Load ms | Memory MB |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| long-short | 24 | engine | 985.18 | 236.51 | 0.97 | 20556 | 66.02 | 196.2 |
| long-short | 24 | ollama | 379.71 | 2127.39 | 294.32 | 451 | 270.18 | 361.9 |
| repeat | 8 | engine | 96.99 | 144.39 | 10.95 | 732 | 68.45 | 196.2 |
| repeat | 8 | ollama | 277.58 | 1593.63 | 311.80 | 303 | 269.00 | 361.9 |
| short-long | 64 | engine | 106.70 | 159.36 | 4.71 | 13482 | 68.16 | 196.2 |
| short-long | 64 | ollama | 280.52 | 1641.88 | 315.62 | 482 | 270.16 | 361.9 |
| short-short | 16 | engine | 102.61 | 155.98 | 9.21 | 1734 | 65.03 | 196.2 |
| short-short | 16 | ollama | 277.17 | 1754.77 | 312.63 | 327 | 268.05 | 361.9 |

## Input tokenization

Same prompt text, tokenized independently by each runtime.

| Case | Engine prompt tokens | Ollama prompt tokens | Match |
|---|---:|---:|:---:|
| long-short | 233 | 233 | yes |
| repeat | 14 | 14 | yes |
| short-long | 17 | 17 | yes |
| short-short | 16 | 16 | yes |

## Cold load

| Runtime | Load ms | TTFT ms |
|---|---:|---:|
| engine | 72.55 | 106.90 |
| ollama | 270.50 | 280.18 |

## Notes

- The engine is a CLI: every measured request is a cold process start, and the
  reported load time is part of that request. Ollama is unloaded before every
  measured request, so it also reloads the model; neither side benefits from a
  cached prompt prefix. Warm Ollama numbers are therefore not shown here.
- Engine `peak memory` is the OS peak working set of the process
  (`GetProcessMemoryInfo`). Ollama memory is the size reported by `/api/ps`,
  which is a different measurement and is not directly comparable.
- Prompt tokens/s is prompt_eval_count divided by prompt processing time.
  Generation tokens/s counts tokens after the first (TTFT) token.
- Ollama runs with `num_gpu: 0`, `temperature: 0`, `seed: 0`, `num_ctx: 8192`.
  The engine is greedy (temperature 0 equivalent) with no KV cache in 1.0.0.

