# Changelog

All notable changes to the Kasalix Inference Engine. Versions follow the roadmap in
`ROADMAP_RULES.md`; a version is not tagged until its acceptance criteria pass.

## 2.0.0 — stable generation and API (2026-10-18)

Scope: `ROADMAP_RULES.md` §8 and [`docs/2.0.0-plan.md`](docs/2.0.0-plan.md). The HTTP layer wraps
the same library the CLI uses: all inference still runs in this engine's own code.

### Added

- HTTP service: `kasalix-engine serve` with `GET /health`, `GET /v1/status`, `GET /v1/models`,
  `POST /v1/models/load`, `POST /v1/models/unload`, `POST /v1/generate`,
  `POST /v1/generate/stream` (Server-Sent Events), `POST /v1/generate/:request_id/cancel`,
  `GET /v1/metrics` and `GET /v1/capabilities` — the contract is documented in
  [`docs/api.md`](docs/api.md) and generated partly from the code that enforces it.
- Structured errors on every endpoint: `error[<code>]` JSON with an HTTP status picked per
  category, and two new codes: `busy` (another generation holds the slot; HTTP 429 with
  `Retry-After`) and `model_not_loaded` (HTTP 409).
- Streaming: SSE with `meta` → `token`* → exactly one terminal `done`/`error` event, each a
  single-line JSON object. Multi-byte prompts reassemble byte-identically to the non-streaming
  response (tested both ways).
- Cancellation: `POST /v1/generate/{id}/cancel`, a client that stops reading a stream, and
  Ctrl+C. Work stops after the forward pass in flight; the request reports
  `finish_reason: "cancelled"` and cancellation is counted as such, never as an error.
- Sampling: `temperature` (0 … 10), `top_k`, `top_p`, `seed` in `src/sampling/` on a seeded PCG32,
  accepted by both `run` and the API with the ranges in `docs/configuration.md`. `temperature: 0`
  keeps the identical greedy path from 1.0.0, so existing output is unchanged; a `seed` without
  heat warns instead of being silently inert.
- Model registry: `--model-dir` scanned for `*.gguf` files, support status probed with the real
  loader (an unsupported file is listed with its error code instead of being hidden), and
  `/v1/models/load` accepts a registry id or an explicit path.
- Vendored `cpp-httplib` 0.18.7 (MIT, pinned, `third_party/cpp-httplib/`) for the HTTP transport,
  plus an own strict JSON request reader (`src/common/json_reader.*`) — notices updated in
  `NOTICE.md`; inference remains entirely in this repository's code.
- Security defaults: bind is `127.0.0.1` only; any other `--host` requires `--allow-remote` and
  logs a warning. Request bodies, prompt size and JSON nesting are bounded before parsing.
- CLI: `serve` with `--host`, `--port` (0 = OS-assigned), `--allow-remote`, `--max-body-bytes`,
  `--keepalive`, `--model-dir`; `run` gains `--temperature`, `--top-k`, `--top-p`, `--seed`.
- Tests: 84 unit/numerical/integration cases (8 of them the API session: single-slot semantics,
  load/unload refusal while generating, preflight validation, cancellation, counters) plus CTest
  entries `api_integration` (protocol against a staged server process) and `api_real_model`
  (when `KASALIX_MODEL_PATH` is set: real chat completion, SSE replay, and
  `examples/api_client.py` as an external consumer).
- Example client: [`examples/api_client.py`](examples/api_client.py), standard library only.
- Documentation: `docs/api.md`, `docs/2.0.0-plan.md`, and updated configuration, architecture,
  security, troubleshooting, roadmap, current-state, README and this changelog.

### Changed

- `ErrorCode` gained `busy` and `model_not_loaded`; the names are part of the CLI and API
  contract.
- Graceful shutdown: SIGINT/SIGTERM stops accepting connections, lets the in-flight request
  finish, releases the model and exits 0 (Ctrl+C in the console is a clean shutdown).

### Known limitations (documented, not hidden)

- One loaded model and one request at a time: a concurrent generation is refused with
  `429 busy` rather than queued — batching and fair scheduling are Version 7.0.0.
- No authentication or TLS: the API refuses non-loopback binds without `--allow-remote`. Putting it
  on a network needs a reverse proxy with authentication (10.0.0).
- Still no KV cache (5.0.0), still CPU-only (6.0.0), still one architecture and three tensor
  types (8.0.0 / 4.0.0).
- Cancellation takes effect at the next token boundary; a forward pass already running completes.

## 1.0.0 — minimal working text inference (2026-10-17, tagged `v1.0.0`)

### Added

- C++20 engine built with CMake ≥ 3.20 (Ninja, explicit targets, `strict` and `debug` presets,
  `KASALIX_WARNINGS_AS_ERRORS`, `KASALIX_SANITIZE` with configure-time capability detection,
  `KASALIX_MODEL_PATH` to enable the real-model smoke test).
- Limited GGUF v2/v3 reader: metadata parsing, tensor index, offset/length/dimension overflow
  checks, rejection of malformed files with stable error codes.
- Tensor types: F32, F16, Q8_0 (row dequantization and in-dot-product Q8_0 product).
- Byte-level BPE tokenizer rebuilt from GGUF metadata (`tokens`, `merges`, token types, special ids,
  pre-tokenizer), with UTF-8 safe decoding.
- `llama` architecture forward pass: RMSNorm, Q/K/V projections with grouped-query attention,
  rotary embeddings in llama.cpp's adjacent-pair layout, causal masked attention, SwiGLU feed
  forward, tied and untied output embeddings, final logits.
- Greedy decoding loop with EOS, stop-token and max-token termination, per-token callback,
  cancellation (Ctrl+C → `cancelled`, exit 130), prefill/decode timing and throughput metrics,
  peak resident memory reporting.
- ChatML prompt construction with id-level control tokens (prompt text cannot inject `<|im_start|>`)
  plus raw completion prompts honoring `add_bos_token`.
- CLI: `kasalix-engine inspect | run | version | help`, `--json` output, `--chat`, `--system`,
  `--prompt-file` (8 MiB limit), `--max-new-tokens`, `--context`, `--threads`, `--quiet`/`--verbose`,
  documented exit codes.
- Tests: 60 unit/numerical/integration cases (GGUF parsing failures, dtype/shape validation,
  dequantization, matvec/RMSNorm/RoPE/softmax/SwiGLU against hand-computed values, tokenizer
  known-answer fixtures from the reference tokenizer, prompt construction, generation stopping,
  cancellation, determinism, thread-count invariance) plus CTest entries for CLI behaviour and a
  real-model smoke test.
- Tooling: `tools/make_tiny_fixture.py` (synthetic GGUF + independent NumPy reference logits),
  `tools/make_smollm2_tokenizer_fixture.py` (reference tokenizer fixtures),
  `tools/benchmark.py` (speed comparison against Ollama, raw JSON/CSV + markdown summary),
  `tools/parity_check.py` (greedy-output comparison against the same weights in Ollama).
- Documentation: `README.md`, `docs/architecture.md`, `docs/supported-models.md`,
  `docs/supported-models.json` (capability manifest), `docs/configuration.md`,
  `docs/benchmarking.md`, `docs/security.md`, `docs/troubleshooting.md`, `docs/roadmap.md`,
  `docs/current-state.md`, `docs/1.0.0-plan.md`, `NOTICE.md`.
- First benchmark and parity runs recorded under `results/` with raw data.

### Fixed

- Rotary embeddings were applied with Hugging Face's half-split pairing. GGUF llama checkpoints are
  permuted for llama.cpp's adjacent `(2i, 2i+1)` pairing, so attention degraded as positions grew:
  short prompts looked correct while longer prompts collapsed into repetition. The layout is now
  pinned by `tests/tensor/ops_test.cpp` and the NumPy reference fixture, and real-model output
  matches the reference runtime for exact-matching prompts (`results/20261017-102134-parity`).
- The benchmark driver no longer passes `--threads 0` (the engine's contract is 1…1024); it resolves
  `0` to the hardware concurrency before calling the engine, so an earlier run that failed every
  engine request with `invalid_request` no longer happens.
- The benchmark now requests `--chat` on the engine so both runtimes evaluate the same ChatML prompt
  (prompt token counts are compared per case in the report), and it unloads Ollama before every
  measured request so llama.cpp's prompt-prefix cache cannot inflate Ollama's prompt speeds.

### Known limitations (documented, not hidden)

- One architecture (`llama`) and three tensor types; everything else is rejected with a specific
  error code.
- No KV cache: decoding re-runs the whole sequence per token (Version 5.0.0).
- Greedy decoding only; sampling settings are rejected rather than ignored.
- CLI only — no HTTP API, streaming endpoint or cancellation endpoint (Version 2.0.0).
- CPU only; no GPU backend and no GPU claim (Version 6.0.0).
- Prompt-processing and decode throughput are far behind llama.cpp (measured, see
  `docs/benchmarking.md`); no optimization is claimed before profiling (Version 7.0.0).
- No ASan/UBSan coverage on the primary MinGW toolchain (runtime unavailable); documented in
  `docs/troubleshooting.md`.
- Greedy output is token-identical to llama.cpp only while the two runtimes' argmax agrees;
  float32 vs int32/quantized activation accumulation can flip a near-tie after a few tokens.

## Planned

- `3.0.0` — runtime configuration and observability … `10.0.0` — production-grade Kasalix engine.
  See `docs/roadmap.md`; those items are **planned, not implemented**.
