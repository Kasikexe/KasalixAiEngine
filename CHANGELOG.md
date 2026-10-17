# Changelog

All notable changes to the Kasalix Inference Engine. Versions follow the roadmap in
`ROADMAP_RULES.md`; a version is not tagged until its acceptance criteria pass.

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

- `2.0.0` — stable generation and API … `10.0.0` — production-grade Kasalix engine. See
  `docs/roadmap.md`; those items are **planned, not implemented**.
