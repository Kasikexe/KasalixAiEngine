# Kasalix Inference Engine

An independently implemented local LLM inference engine written in C++20. Version **2.0.0** loads
one explicitly supported GGUF model, tokenizes prompts itself, runs its own CPU forward pass, and
generates text with exact greedy decoding by default — or seeded `temperature`/`top_k`/`top_p`
sampling on request — from the CLI **or** from a local HTTP API with streaming and cancellation.

The engine does **not** call Ollama, `llama.cpp`/`llama-server`, or any remote model API. Ollama is
used only as an external comparison target in `tools/benchmark.py` and `tools/parity_check.py`.

- Roadmap and engineering rules: [`ROADMAP_RULES.md`](ROADMAP_RULES.md)
- What was inspected and decided in each milestone: [`docs/current-state.md`](docs/current-state.md),
  [`docs/1.0.0-plan.md`](docs/1.0.0-plan.md), [`docs/2.0.0-plan.md`](docs/2.0.0-plan.md)
- Supported model and capabilities: [`docs/supported-models.md`](docs/supported-models.md)
- Interface contract (CLI + HTTP API: routes, JSON, SSE, errors, limits): [`docs/api.md`](docs/api.md)
- Example API client (stdlib only): [`examples/api_client.py`](examples/api_client.py)
- Model file provenance and the Ollama comparison Modelfile: [`models/README.md`](models/README.md)
- What changed in this release: [`CHANGELOG.md`](CHANGELOG.md), third-party notices: [`NOTICE.md`](NOTICE.md)

## Status at a glance

| Area | 2.0.0 status |
|---|---|
| Model format | GGUF v2/v3 reader for the `llama` architecture only |
| Tensor types | F32, F16, Q8_0 (anything else is rejected) |
| Model | SmolLM2-135M-Instruct Q8_0 (Apache-2.0), see `docs/supported-models.md` |
| Tokenizer | byte-level BPE (`tokenizer.ggml.model = gpt2`) read from the GGUF metadata |
| Backend | CPU only, FP32 activations, persistent thread pool |
| Decoding | exact greedy by default (bit-identical to 1.0.0); `temperature`/`top_k`/`top_p`/`seed` implemented, range-checked |
| Service | CLI (`inspect`, `run`, `serve`) + local HTTP API: generate, SSE stream, cancel, models, metrics — `docs/api.md` |
| Concurrency | one generation at a time (`429 busy` instead of an invisible queue); load/unload protected |
| KV cache | none; every generated token re-runs the whole sequence (5.0.0) |
| Tests | 84 unit/numerical/integration cases + 8 CTest entries (2 real-model, with `KASALIX_MODEL_PATH`) |

## Build

Requirements: CMake ≥ 3.20, a C++20 compiler, Ninja or another generator.

```bash
cmake -S . -B build/strict -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DKASALIX_WARNINGS_AS_ERRORS=ON \
  -DKASALIX_MODEL_PATH=models/SmolLM2-135M-Instruct-Q8_0.gguf
cmake --build build/strict
ctest --test-dir build/strict --output-on-failure
```

`KASALIX_MODEL_PATH` is optional: when it is set, CTest also runs the real-model smoke test and the
real-model HTTP API test. `CMakePresets.json` provides `default`, `strict` (warnings as errors) and
`debug` (`-DKASALIX_SANITIZE=ON`, where the toolchain supports sanitizers).

## Get the supported model

Weights are not committed to this repository.

```bash
mkdir -p models
curl -L --fail -o models/SmolLM2-135M-Instruct-Q8_0.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf
sha256sum models/SmolLM2-135M-Instruct-Q8_0.gguf
# 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83  (144,811,360 bytes)
```

## Run

```bash
# Inspect: what the engine detected, and what it refuses to claim
./build/strict/kasalix-engine inspect --model models/SmolLM2-135M-Instruct-Q8_0.gguf

# One-shot generation (raw completion)
./build/strict/kasalix-engine run \
  --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --prompt "The capital of France is" --max-new-tokens 16

# Instruction/chat prompting (ChatML) with machine-readable JSON
./build/strict/kasalix-engine run \
  --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --prompt "What is the capital of France?" --chat \
  --max-new-tokens 32 --json --quiet
```

`--chat` wraps the prompt in the model's ChatML control tokens. The engine does not synthesize a
system message; pass `--system "..."` to add one explicitly. `inspect --json` reports
`prompt_format` and `capabilities` derived from the tokenizer that was actually loaded.

## Serve the HTTP API

```bash
# Loopback only (127.0.0.1:8086) by default; --allow-remote is required to bind anything else
./build/strict/kasalix-engine serve \
  --model models/SmolLM2-135M-Instruct-Q8_0.gguf --model-dir models

# In another terminal: stream tokens from a stdlib-only client
python examples/api_client.py generate "What is the capital of France?" --chat --stream
python examples/api_client.py status
```

One generation is served at a time (a second request gets `429 busy`), cancellation is
`POST /v1/generate/<id>/cancel`, and Ctrl+C shuts down gracefully with exit 0. The full contract —
routes, JSON fields, SSE events, error codes, limits, security posture — is
[`docs/api.md`](docs/api.md).

## Smoke test example

```bash
bash examples/smoke-test.sh
```

Runs version, inspect, a raw completion, a ChatML request with JSON metrics, and verifies that an
unsupported setting is rejected.

## Benchmark and parity tooling

```bash
# Fair CPU-vs-CPU comparison on the identical GGUF file (Ollama unloaded per request)
python tools/benchmark.py \
  --engine build/strict/kasalix-engine.exe \
  --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --ollama-model local/smollm2:q8 --runs 3 --warmups 1

# Greedy-output comparison against the same weights in Ollama
python tools/parity_check.py \
  --engine build/strict/kasalix-engine.exe \
  --model models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --ollama-model local/smollm2:q8 --max-new-tokens 32
```

Both tools need the same GGUF registered with Ollama as `local/smollm2:q8`; see
[`models/README.md`](models/README.md) for the verified `ollama create` command (relative `FROM`
paths fail on this setup).

Raw data lands in `results/<timestamp>/` (benchmark) and `results/<timestamp>-parity/` (parity).
Measured results for this working tree are recorded in
[`docs/benchmarking.md`](docs/benchmarking.md).

## Known limitations (2.0.0)

- One architecture (`llama`) and three tensor types (F32, F16, Q8_0). Other GGUF models fail with
  `unsupported_architecture` / `unsupported_quantization` instead of being guessed at.
- No KV cache: generation cost grows with the whole sequence, so long prompts are slow. This is
  Version 5.0.0 work, and the benchmark numbers show it plainly.
- Greedy remains the default; sampling exists but only three knobs do (`temperature`, `top-k`,
  `top-p`, plus `seed`) — min-p, grammar-constrained and repetition-penalty sampling are not
  implemented.
- The HTTP API has **no authentication and no TLS**: it listens on loopback unless `--allow-remote`
  is passed, serves one request at a time (`429 busy`) and keeps one model loaded. Authentication
  is 10.0.0; batching and multi-model serving are 7.0.0. Cancellation takes effect at the next
  token boundary — a forward pass already running completes.
- No GPU backend.
- Exact token-for-token equality with llama.cpp is not guaranteed: the engine accumulates Q8_0
  blocks in float32 while llama.cpp uses int32 accumulation, so greedy decoding can diverge after a
  near-tie. See `docs/benchmarking.md` for measured parity.
- Tokenizer Unicode classification outside ASCII is an approximation; 21 byte values have no
  single-byte token in this vocabulary and are dropped with a warning, matching the reference
  tokenizer.

## License

Apache-2.0 for the engine (see [`LICENSE`](LICENSE)); model weights and tokenizer data are
third-party and covered in [`NOTICE.md`](NOTICE.md).
