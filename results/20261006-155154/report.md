# KasalixAiEngine vs Ollama - V1 benchmark

Generated 2026-10-06T15:52:53+02:00

Host: Windows-11-10.0.26200-SP0 | 16 CPU cores | 33.4 GB RAM
Ollama: ollama version is 0.35.1

> Both engines ran the same prompts on the same GGUF weights (read from Ollama's own blob store) with reasoning disabled.

## Which backend each engine actually used

This is measured, not assumed. Our engine's device comes from the running
llama-server's log; Ollama's comes from the PROCESSOR column of `ollama ps`.

| Engine | Model | Backend | Verbatim evidence |
|---|---|---|---|
| Kasalix Engine | `qwen3:1.7b` | VULKAN: AMD Radeon RX 7800 XT | `AMD Radeon RX 7800 XT` |
| Ollama | `qwen3:1.7b` | Ollama: 100% GPU | `100% GPU` |

## Model compatibility

Every model was actually loaded, not assumed to work.

| Model | Engine | Loads | Note |
|---|---|---|---|
| `deepseek-v2:16b` | Kasalix Engine | yes | 8,312.0 ms to load |
| `deepseek-v2:16b` | Ollama | yes | 10,788.9 ms to load |
| `gemma4:12b` | Kasalix Engine | yes | 7,873.1 ms to load |
| `gemma4:12b` | Ollama | yes | 8,340.7 ms to load |
| `huihui_ai/qwen3.5-abliterated:9b` | Kasalix Engine | **no** | 0.00.530.488 E llama_model_load: error loading model: error loading model hyperparameters: key qwen35.rope.dimension_sections has wrong array length; expected 4 |
| `huihui_ai/qwen3.5-abliterated:9b` | Ollama | yes | 7,402.7 ms to load |
| `qwen3.5:9b` | Kasalix Engine | **no** | 0.00.551.609 E llama_model_load: error loading model: error loading model hyperparameters: key qwen35.rope.dimension_sections has wrong array length; expected 4 |
| `qwen3.5:9b` | Ollama | yes | 6,247.3 ms to load |
| `qwen3:1.7b` | Kasalix Engine | yes | 2,148.9 ms to load |
| `qwen3:1.7b` | Ollama | yes | 2,686.8 ms to load |

## Speed

Median of 3 repetitions. `max_tokens`=96, temperature=0.0.

### `qwen3:1.7b`

| Engine | Backend | Cold start | TTFT (ms) | Decode (tok/s) | Peak RSS (MB) |
|---|---|---|---|---|---|
| Kasalix Engine | VULKAN: AMD Radeon RX 7800 XT | 3,822 ms | 26 | 258.3 | 1,436 |
| Ollama | Ollama: 100% GPU | 2,830 ms | 271 | 183.4 | 212 |

## Quality

Deterministic checks only: JSON parses, regex matches, exact matches, counts.
Manual-review prompts are captured but excluded from the pass rate.

| Engine | Model | Passed | Pass rate | Unscored (manual) |
|---|---|---|---|---|
| Kasalix Engine | `qwen3:1.7b` | 60/60 | 100.0% | 3 |
| Ollama | `qwen3:1.7b` | 60/60 | 100.0% | 3 |

> **This suite did not discriminate.** Both engines scored 100%. At this model size these prompts are too easy to separate the engines, so treat this as a floor, not a quality tie. Harder prompts or a larger model would be needed to say anything useful here.

### Pass rate by category

| Category | Kasalix Engine | Ollama |
|---|---|---|
| code | 100% | 100% |
| factual_recall | 100% | 100% |
| instruction_following | 100% | 100% |
| json_format | 100% | 100% |
| multilingual | 100% | 100% |
| reasoning | 100% | 100% |
| refusal | 100% | 100% |

## Reading the memory numbers

Peak RSS is **not** a like-for-like comparison between these two engines, and
should not be read as one:

- Ollama keeps the weights GPU-resident. With a 1.4 GB model reported at
  `100% GPU`, its `ollama.exe` process holds roughly 60 MB of host RSS.
- `llama-server.exe` on Windows maps the same GGUF into the host working set,
  so it shows the full model size in RSS *as well as* in VRAM.

That difference is how each runtime maps weights, not evidence that one is
leaner. Both engines' serving processes are counted, so the method is fair even
though the number is not directly comparable. Peak VRAM is the more meaningful
memory figure on this hardware, and it also has to be read as best-effort: it
comes from the Windows GPU performance counters, which aggregate across all
adapters rather than reporting the 7800 XT alone.

## Method

- Both engines ran the same 21 single-turn prompts in the same order.
- Identical weights: both read the same GGUF blobs from Ollama's model store.
- Reasoning mode disabled on both sides, so token counts are comparable.
- Cold start includes model load; warm runs reuse a resident model.
- Throughput is the backend's own reported rate when available, client-measured otherwise.
- Peak RSS counts each engine's serving processes: our `llama-server.exe` child, and Ollama's out-of-tree daemon. Comparing one against only our own tree would overstate our advantage by more than a gigabyte.
- Total run time: 103.1 s
