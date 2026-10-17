# Roadmap status

Versions are milestones, not dates. Items below are marked **implemented** only if they are built,
tested and documented in this tree. Everything else is **planned**. The specification is
[`ROADMAP_RULES.md`](../ROADMAP_RULES.md).

## 1.0.0 — Minimal working text inference — **implemented and released as `v1.0.0`**

Built and tested:

- CMake ≥ 3.20 project (C++20, Ninja, explicit targets, `strict`/`debug` presets, warnings-as-errors
  option), formatting config (`.clang-format`).
- Limited GGUF v2/v3 reader with bounds checks; F32, F16, Q8_0 tensor types only.
- Byte-level BPE tokenizer built from GGUF metadata, with reference known-answer fixtures.
- Minimal tensor layer (shape/dtype/stride-by-dtype validation, row dequantization).
- Required CPU operations: matvec (F32/F16/Q8_0), RMSNorm, RoPE (llama.cpp adjacent-pair layout),
  masked causal GQA attention, SwiGLU, residual add, argmax.
- One decoder-only architecture: `llama`, with a strict `ModelConfig` validator.
- Greedy decoding with EOS, stop-token and max-token stopping, per-token callback, metrics.
- CLI: `inspect`, `run`, `version`, `help` with JSON output and stable error codes.
- Clear unsupported-model errors (`unsupported_architecture`, `unsupported_quantization`, …).
- 60 unit/numerical/integration test cases + 6 CTest entries (including a real-model smoke test
  when `-DKASALIX_MODEL_PATH` is set).
- Documentation: `README.md`, this roadmap, `architecture.md`, `supported-models.md` +
  `supported-models.json`, `configuration.md`, `benchmarking.md`, `security.md`,
  `troubleshooting.md`, `current-state.md`, `1.0.0-plan.md`, `CHANGELOG.md`, `NOTICE.md`.
- First Ollama speed comparison saved under `results/20261017-102702/` (raw JSON, CSV, summary,
  binary SHA-256; a repeat run in `results/20261017-093510/`), plus a greedy parity comparison under
  `results/20261017-102134-parity/`.

Known limitations of 1.0.0 (documented, not hidden): no KV cache (5.0.0), greedy only, one
architecture and three tensor types, CLI only (no HTTP API — 2.0.0), no GPU (6.0.0), no sampling.

## 2.0.0 — Stable generation and API — **planned**

Local HTTP service, health/status, model discovery + load/unload, text generation, SSE streaming,
cancellation, implemented generation parameters, structured errors, graceful shutdown, Python
client/example, API docs and integration tests.

## 3.0.0 — Runtime configuration and observability — **planned**

Validated configuration file, runtime status/capability endpoints, load/prefill/decode/memory
metrics export, CPU thread configuration, documented request-vs-active settings, stable schema and
migration notes.

## 4.0.0 — Quantization and memory efficiency — **planned**

Selected quantization types with reference tests, scale/block validation, memory estimation vs
measured memory, allocation profiling, copy reduction.

## 5.0.0 — KV cache and longer contexts — **planned**

Correct key/value cache for `llama`, cache shape/dtype/device reporting, position and context
handling, cache reset and per-request lifecycle, bounded cache policy, cached-vs-uncached
tolerance tests, measured long-prompt improvement.

## 6.0.0 — GPU acceleration — **planned**

Backend abstraction with explicit device capabilities, evaluation of Vulkan/DirectML/ROCm on the
actual hardware (AMD RX 7800 XT — CUDA is not assumed), device selection and explicit fallback
policy with truthful status reporting, CPU/GPU numerical comparisons, separate prompt/generation
benchmarks.

## 7.0.0 — Performance, batching and scheduling — **planned**

Profiling of major stages, hot-path optimization with before/after measurements, allocation/data
movement reduction, request queue limits and fairness, batching where measurable, concurrency
safety, backpressure, re-run of the Ollama suite.

## 8.0.0 — Mixture-of-Experts and advanced models — **planned**

A named MoE architecture with documented routing, router/expert numerical tests, expert memory
accounting, clear rejection of unsupported MoE variants.

## 9.0.0 — Multimodal inputs and outputs — **planned**

Individually scoped: image input, audio input, audio output, validated structured outputs. Each
modality needs its own preprocessing pipeline, named licensed test model, capability discovery and
size limits.

## 10.0.0 — Production-grade Kasalix engine — **planned**

Stable API/config contracts, supported matrix, failure recovery, secure defaults, request limits
and timeouts, installation/upgrade docs, reproducible benchmark suite, versioning policy,
third-party notices, CI, maturity labels.

## Cross-version quality gates for 1.0.0 (reviewed 2026-10-17)

- [x] Clean warnings-as-errors build with zero project warnings.
- [x] `clang-format` clean over `src/` and `tests/` (`clang-format --dry-run --Werror`).
- [x] Static analysis: GCC `-fanalyzer` clean over the project's sources.
- [x] Full `ctest` green, including the real-model smoke test.
- [x] Architecture/tensor/tokenizer validation and rejection paths tested.
- [x] Non-finite detection, EOS/stop/length stopping, determinism tested.
- [x] Baseline benchmark with hardware/software/model/quantization recorded.
- [ ] Sanitizer run (blocked: MinGW toolchain has no ASan/UBSan runtime — documented in
      `troubleshooting.md`).
- [x] Release tag `v1.0.0` created after the acceptance review (verification table in
      `docs/current-state.md`); the sanitizer gate below is the one item left open and it is
      environment-blocked (no ASan/UBSan runtime in this toolchain), not a correctness failure.
