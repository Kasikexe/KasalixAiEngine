# KasalixAiEngine

A self-hosted LLM inference engine for Windows, built to be dropped into **Kasalix Ai Chat** as a
replacement for Ollama, plus a plan to measure honestly whether that replacement is actually an
improvement.

**Status: V1 done.** The engine runs a real model on your GPU, serves an OpenAI-compatible API,
and the benchmark suite (`bench/`) compares it against Ollama on identical weights — results are
committed under `results/<timestamp>/`.

---

## What this is (and what it is not)

llama.cpp is the inference engine. This project is the layer around it: model registry, process
lifecycle, an OpenAI-compatible HTTP surface, and honest telemetry about which device served each
request.

We wrap the **official prebuilt `llama-server.exe`** rather than binding to llama.cpp from Python.
The reason is concrete: `llama-cpp-python` publishes **no Windows wheels** (PyPI ships source only),
so using it requires installing Visual Studio and MSVC. The prebuilt Vulkan archive needs nothing,
and on this machine it gives us the GPU with no build step.

---

## Verified on this machine

| Fact | Value |
|---|---|
| GPU | AMD Radeon RX 7800 XT (16368 MiB) via Vulkan |
| llama.cpp build | `b11393`, `llama-b11393-bin-win-vulkan-x64.zip` |
| Archive SHA-256 | matches the digest published in the GitHub release |
| CPU fallback | `KASALIX_BACKEND=cpu` forces CPU and says so |
| Measured | ~240-265 tok/s decode, ~18-55 ms TTFT on `qwen3:1.7b` |

`llama-server --list-devices` reports:

```
Available devices:
  Vulkan0: AMD Radeon RX 7800 XT (16368 MiB, 15409 MiB free)
  Vulkan1: AMD Radeon(TM) Graphics (16186 MiB, 15377 MiB free)
```

and the running server confirms it actually offloaded:

```
llama_prepare_model_devices: using device Vulkan0 (AMD Radeon RX 7800 XT) (unknown id) - 15409 MiB free
load_tensors: offloaded 29/29 layers to GPU
      Vulkan0 model buffer size =  1123.71 MiB
```

The engine captures those lines and reports them through `/health` and `/metrics`. If the log ever
fails to show GPU offload, the engine **downgrades its own reported backend to `cpu`** rather than
claiming an acceleration that did not happen.

---

## Setup

```bash
powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
```

The script downloads the archive, verifies its SHA-256 against the digest published in the GitHub
release metadata, extracts it, prints the detected devices, and creates the virtualenv. No Visual
Studio, no CUDA toolkit, no CMake.

Manual equivalent:

```bash
uv venv && uv pip install -e .
```

---

## Usage

```bash
kasalix-engine info                       # paths, settings, detected backend, models
kasalix-engine models                     # resolvable models and their weights digests
kasalix-engine load qwen3:1.7b            # start a server, report weights + device
kasalix-engine ask "hello"                # one-shot generation
kasalix-engine ask "hello" --stream       # streamed, with per-request timings
kasalix-engine serve --port 8080          # OpenAI-compatible HTTP API
```

### HTTP

```bash
# non-streaming
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3:1.7b","messages":[{"role":"user","content":"Say hello in 3 words."}],"max_tokens":30}'

# streaming (SSE, OpenAI framing, terminated by [DONE])
curl -N -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3:1.7b","messages":[{"role":"user","content":"Count: one two three"}],"stream":true}'
```

| Route | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible completion, streaming or buffered |
| `GET /v1/models` | Resolvable models with weights provenance |
| `POST /v1/load` | Load or swap models |
| `GET /health` | Readiness plus the backend actually in use |
| `GET /metrics` | Full telemetry and request counters |
| `GET /docs` | OpenAPI UI |

Each completion carries a `kasalix` block with TTFT, tokens/sec, prefill rate, and the device.

---

## Identical weights: the point of the whole comparison

Ollama stores weights as content-addressed blobs and records them in a manifest.
`engine/registry.py` reads that manifest and points at **the same blob**, so our engine and Ollama run
byte-identical weights:

```
qwen3:1.7b -> ~/.ollama/models/blobs/sha256-3d0b790534fe4b79525fc3692950408dca41171676ed7e21db57af5c65ef6ab6
```

No re-quantization, no second copy, no weight-mismatch confound. Every benchmark number in
`results/` comes from these same files.

---

## Known limitation: model compatibility

`qwen3.5:9b` (and the `huihui_ai` variant) **fail to load** with llama.cpp `b11393`:

```
error loading model hyperparameters: key qwen35.rope.dimension_sections has wrong array length; expected 4, got 3
```

This is a GGUF-metadata layout mismatch between Ollama's build of that model and this llama.cpp
release, not an engine defect. Ollama carries a newer architecture patch that upstream `b11393` does
not. The engine surfaces the failure with the real cause and a log tail rather than a generic timeout.

Compatibility is **probed, never hardcoded**: the runner loads every registry model on every engine
and prints the matrix in each report. As of the committed run, `gemma4:12b` and `deepseek-v2:16b`
load on both engines; the two `qwen3.5` variants load only on Ollama.

If a newer llama.cpp build supports `qwen35`, bumping `KASALIX_TAG` in the setup script is the fix.

---

## Single-turn by design

V1 keeps no conversation context. Sending more than one message returns HTTP 400 with an
explanation rather than silently dropping earlier turns — silently ignoring them would corrupt any
quality comparison between engines.

Thinking mode is **off by default** (`"think": false`). Qwen3-style models otherwise emit a
reasoning block that inflates token counts and latency; leaving it on makes two engines look
different when only their thinking settings differed. When enabled, reasoning text is streamed
separately as `reasoning_content` and never dropped.

---

## Layout

```
engine/
  config.py        paths and env-overridable settings
  backend.py       device discovery; the single source of truth for the backend
  registry.py      model -> GGUF, reusing Ollama's blobs
  runtime.py       LLM facade: chat, stream, warm, swap, stats
  api.py           FastAPI, OpenAI-compatible
  cli.py           kasalix-engine
  providers/
    base.py        Provider interface
    llamacpp.py    llama-server.exe process manager
    ollama.py      Ollama control-group provider used by the benchmark
bench/
  prompts.yaml     single-turn prompt suite, 7 categories
  metrics.py       TTFT / decode / prefill, RAM + VRAM sampling
  quality.py       deterministic checks (parse, regex, exact match, counts)
  runner.py        orchestrates probes, cold/warm runs, 3-repetition medians
  report.py        report.md + results.json + index.html (no CDN)
scripts/setup_windows.ps1
```

Every backend-affecting setting has an env override: `KASALIX_BACKEND`, `KASALIX_CTX`,
`KASALIX_NGL`, `KASALIX_THREADS`, `KASALIX_MODEL`, `KASALIX_PORT`, `KASALIX_LLAMACPP_DIR`,
`KASALIX_OLLAMA_HOME`, `KASALIX_BOOT_TIMEOUT`.

---

## Benchmark

```
uv run python -m bench.runner --repeats 3 --max-tokens 96
```

Engine vs Ollama on identical weights: TTFT, decode and prefill throughput, peak RAM/VRAM, cold vs
warm start, a deterministic quality suite, and the backend each engine *actually* used — read from
the running llama-server's log for us and the PROCESSOR column of `ollama ps` for Ollama — printed
in every report even when unflattering. Output: `results/<timestamp>/{report.md,results.json,index.html}`.

Headline from the committed run (`qwen3:1.7b`, thinking disabled on both sides, median of 3 warm
runs and 3 independent cold starts): Kasalix ~254 tok/s decode at ~28 ms TTFT vs Ollama ~176 tok/s
at ~295 ms TTFT; backends `vulkan` / `AMD Radeon RX 7800 XT` vs `100% GPU`; quality 60/60
both (the suite did not discriminate). The report also renders every prompt's answer from both
engines side by side for human review. Read the memory caveat before drawing efficiency conclusions
from RSS — the two engines account for model memory in host RAM vs VRAM differently.