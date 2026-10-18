# Architecture (2.0.0)

The engine is a C++20 static library (`kasalix_core`) with two frontends over it: a thin CLI
(`kasalix-engine run|inspect|version`) and, since 2.0.0, a local HTTP service
(`kasalix-engine serve`). Both call the same `engine::Engine`; there is exactly one inference code
path and no network access is involved in inference itself.

```text
main.cpp
  └─ config/cli.cpp        argument parsing -> RunOptions / ServeOptions -> JSON or text
       ├─ engine/engine.cpp      orchestration: load, prompt, generate, report
       │    ├─ model/gguf.cpp        GGUF v2/v3 metadata + tensor index (bounds-checked)
       │    ├─ model/config.cpp      architecture validation -> ModelConfig
       │    ├─ model/model.cpp       tensor binding, weights kept in their file dtype
       │    ├─ tokenizer/tokenizer.cpp  byte-level BPE built from GGUF metadata
       │    ├─ model/prompt.cpp      ChatML / raw prompt construction
       │    ├─ model/forward.cpp     llama decoder forward pass
       │    │    ├─ ops/ops.cpp          matvec (F32/F16/Q8_0), RMSNorm, RoPE, softmax, SwiGLU
       │    │    ├─ tensor/tensor.cpp    shape/dtype/byte-size validation, row dequantization
       │    │    └─ backend/cpu/thread_pool.cpp  persistent worker pool
       │    └─ generation/generator.cpp  decode loop, EOS/stop/length, cancellation, metrics
       │         └─ sampling/sampler.cpp     greedy / temperature / top-k / top-p (PCG32 z64)
       └─ api/server.cpp   HTTP routes + SSE over vendored cpp-httplib (transport only)
            └─ api/session.cpp  single-slot lifecycle: registry, load/unload, count, cancel
                 uses engine/engine.cpp (same calls as the CLI)
```

Supporting modules: `common/error.*` (stable error codes), `common/json.*` (output writer),
`common/json_reader.*` (strict request-body reader: bounded depth/size, typed accessors),
`logging/log.*`, `memory/process_memory.cpp` (peak working set), `metrics/metrics.cpp`
(prefill/decode timings), `sampling/sampler.cpp` (seeded selection; `sampling/greedy.cpp` is the
argmax it delegates to), `tokenizer/utf8.cpp` (decode safety).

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
7. `Generator::generate` loops: run forward, `Sampler::select` (exact argmax when no sampling
   setting is active), stop checks (EOS/stop ids/length/context), callback per token, optional
   cancellation, and timing/metrics accumulation.

For an HTTP request the same steps run inside `api/session.cpp`: the request body is parsed by the
strict JSON reader, validated against the **loaded** model (so a prompt is rejected before any
compute, not after), the generation takes the session's single slot, and each token callback is
flushed as an SSE `token` event. The HTTP layer holds no engine internals — requests are plain
values, results are plain structs.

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

## HTTP layer (2.0.0)

`api/server.cpp` owns routing, status codes and the SSE response; `api/session.cpp` owns the
process-wide state: which model is loaded, which request currently holds the generation slot, and
the counters `/v1/metrics` reports. Design points that keep the invariants from being weakened:

- **Single slot.** One generation at a time behind a mutex check; a second request is refused with
  `429 busy` immediately (batching is 7.0.0), and `load`/`unload` are refused while a generation
  runs, so a model can never be freed underneath a forward pass.
- **Validation first.** Every field, range and the prompt-vs-context budget are checked before the
  first byte of a stream is written; the stream's preflight failure is therefore a plain JSON `4xx`.
- **Cancellation without preemption.** The session holds the request id → cancel-flag map; the
  flag is checked between forward passes (the existing `CancelCheck` hook), and an SSE write
  failure means the client is gone and cancels the same way.
- **Truthful reporting.** The server reports `backend: "cpu"` and loads/unloads through the engine's
  own loader, so `/v1/models` marks a file unsupported based on what the loader actually decided.

Threading: cpp-httplib serves handlers on its worker pool while the engine keeps its own compute
pool; the two never overlap on inference because only one request can hold the generation slot.
Shutdown is an atomic flag: the CLI's serve loop stops the server, the in-flight request finishes or
cancels, joins its threads and exits `0`.
