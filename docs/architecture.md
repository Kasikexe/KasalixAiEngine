# Architecture (1.0.0)

The engine is a C++20 static library (`kasalix_core`) plus a thin CLI (`kasalix-engine`). 1.0.0 is
deliberately a CLI: the process boundary keeps this milestone testable on its own, and the HTTP
service in 2.0.0 will wrap the same library.

```text
main.cpp
  └─ config/cli.cpp        argument parsing -> RunOptions -> JSON or text rendering
       └─ engine/engine.cpp      orchestration: load, prompt, generate, report
            ├─ model/gguf.cpp        GGUF v2/v3 metadata + tensor index (bounds-checked)
            ├─ model/config.cpp      architecture validation -> ModelConfig
            ├─ model/model.cpp       tensor binding, weights kept in their file dtype
            ├─ tokenizer/tokenizer.cpp  byte-level BPE built from GGUF metadata
            ├─ model/prompt.cpp      ChatML / raw prompt construction
            ├─ model/forward.cpp     llama decoder forward pass
            │    ├─ ops/ops.cpp          matvec (F32/F16/Q8_0), RMSNorm, RoPE, softmax, SwiGLU
            │    ├─ tensor/tensor.cpp    shape/dtype/byte-size validation, row dequantization
            │    └─ backend/cpu/thread_pool.cpp  persistent worker pool
            └─ generation/generator.cpp  greedy loop, EOS/stop/length, cancellation, metrics
```

Supporting modules: `common/error.*` (stable error codes), `common/json.*` (output only),
`logging/log.*`, `memory/process_memory.cpp` (peak working set), `metrics/metrics.cpp`
(prefill/decode timings), `sampling/greedy.cpp` (argmax), `tokenizer/utf8.cpp` (decode safety).

## Data flow of one request

1. `GgufFile::open` maps metadata and the tensor index; every offset/length is validated against the
   file size before anything is read.
2. `ModelConfig::from_gguf` reads the `llama.*` metadata, validates dimensions (heads divide evenly,
   head dim even for RoPE, context > 0, vocabulary > 0) and rejects unsupported rope scaling types.
   Unknown metadata is not reinterpreted.
3. `Model::load` binds each required tensor by role with `require_shape`, checks its dtype is
   supported, and keeps quantized bytes in memory (no floating-point copy of the weights).
4. The tokenizer is rebuilt from `tokenizer.ggml.tokens` / `merges` / token types / pre-tokenizer.
5. The prompt is either raw (optional BOS per metadata) or ChatML, built from ids so prompt text
   cannot inject control tokens.
6. `ForwardPass::forward(tokens)` runs the whole sequence and returns the logits row of the last
   position. Activations are reused buffers owned by `ForwardPass`; `ensure_capacity` grows them in
   powers of two up to the model context and never reallocates per token.
7. `Generator::generate` loops: run forward, argmax, stop checks (EOS/stop ids/length/context),
   callback per token, optional cancellation, and timing/metrics accumulation.

## Invariants

- **No unchecked indexing.** Tensor shapes, dtypes, token ids and prompt lengths are validated before
  use; violations raise `Error` with a code from `ErrorCode`.
- **Weights stay in file dtype.** Q8_0/F16 weights are dequantized inside the dot product, once per
  row element; F32 weights are used directly.
- **Determinism.** With a fixed prompt, thread count does not change results: parallel work is
  partitioned over independent sequence positions, and reduction order inside a single dot product is
  a plain sequential loop. `forward.thread_count_does_not_change_results` pins this.
- **RoPE layout.** GGUF llama checkpoints are permuted for llama.cpp's adjacent-pair rotary layout.
  Rotating Hugging Face's half-split pairs instead corrupts attention as positions grow; see
  `docs/troubleshooting.md` for the symptom this caused during development.
- **No hidden execution paths.** The only compute backend is the CPU code in `ops/`; there is no
  call into Ollama, `llama.cpp` or any external runtime, and the CLI reports the backend it used.

## Threading

One persistent `ThreadPool` is created per run (`--threads`, default = hardware concurrency). Stages
that are independent across sequence positions (QKV projections, attention, output projection, FFN)
are parallelized over positions; the output-projection matvec parallelizes over rows. Nested
parallelism is avoided, and no lock is held while doing arithmetic.

## Performance shape of 1.0.0 (measured)

- Prompt processing: parallel over positions, ~150-250 prompt tokens/s on the target model.
- Decoding: one full-sequence forward pass per token, so tokens/s falls as the sequence grows
  (≈9 tok/s for a 16-token prompt, ≈1 tok/s for a 233-token prompt). A KV cache (Version 5.0.0)
  is the fix; 1.0.0 reports the numbers rather than hiding them.

## Where 2.0.0+ plugs in

`engine/engine.{h,cpp}` already exposes `inspect()`, `run()` and a per-token callback plus metrics,
which is what an HTTP layer needs (`/v1/status`, `/v1/models`, `/v1/generate[/stream]`,
`/v1/metrics`, cancellation). No engine internals are exposed to callers: requests are plain values
and results are plain structs.
