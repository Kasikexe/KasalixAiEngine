# Kasalix Inference Engine — Restart-from-Scratch Engineering Specification

**Project:** Kasalix Inference Engine  

**Document type:** Product requirements, technical architecture, implementation roadmap, and coding-agent instructions  

**Roadmap:** `1.0.0` through `10.0.0`  

**Primary goal:** Build an independently implemented local LLM inference engine that Kasalix AI Chat can control directly, without requiring Ollama or llama.cpp as its inference runtime.



---



## 0. Instructions for the coding agent



You are responsible for planning, implementing, testing, documenting, and incrementally improving the Kasalix Inference Engine.



Treat this document as the project specification, not as permission to claim features that have not been implemented. Inspect the repository first, then produce a short implementation plan based on the actual files and environment. Preserve useful existing project knowledge in documentation, but do not preserve old implementation code merely because it exists.



### Mandatory rules



1. **Start from a clean, deliberate architecture.** Do not blindly modify the old engine. Inspect it, identify reusable requirements and integration contracts, then create a clean implementation structure.

2. **Do not use Ollama as the engine.** The finished engine must load and execute supported models itself. Ollama may be used only as an external comparison target during benchmarks.

3. **Do not use llama.cpp as the inference backend.** Do not wrap `llama-server`, call `llama-cli`, link against llama.cpp, or secretly delegate generation to it. The purpose is to build an independently implemented runtime. You may study public specifications and use them to understand model formats and algorithms.

4. **Do not confuse file-format support with inference support.** Detect and clearly report unsupported models. Never claim a model format or architecture works merely because the file can be opened.

5. **Build in verified stages.** Each milestone must compile, pass its required tests, and have documented limitations before proceeding.

6. **Keep the engine separate from the Kasalix application.** The engine should expose a stable local API. The Python Kasalix server should be able to call it without embedding engine internals.

7. **Do not rewrite the Kasalix server unless required for integration.** First implement and test the engine as an independent program.

8. **Do not optimize by guessing.** Add benchmarks and profiling before making performance claims.

9. **No fake outputs.** A test response must come from actual model inference, not a hard-coded answer, a remote API, Ollama, or a fallback hidden from the user.

10. **No silent fallback.** If GPU execution fails and CPU fallback is allowed, report that fallback in status and logs. Make fallback behavior configurable.

11. **Respect licenses.** Document the licenses of dependencies, tokenizer files, model weights, test fixtures, and any copied code. Do not copy implementation code without permission.

12. **Keep the project runnable.** Provide setup instructions, development commands, configuration examples, smoke tests, and clear error messages.

13. **Do not implement all ten major versions in one untested code dump.** Complete each milestone in order.

14. **Use a sensible language split.** The required proposal is modern C++ for the engine. Keep narrowly scoped native components only when measurements justify them; do not switch the core engine to another language.

15. **Be honest about hardware.** The developer's desktop has an AMD Radeon RX 7800 XT and 32 GB DDR5 RAM; a laptop may have an NVIDIA GTX 1650 and 16 GB RAM. Do not assume CUDA is available on the AMD desktop. CPU inference must remain available.

16. **Do not require internet access to run inference after dependencies and model files have been obtained.** The engine is intended for local/offline-friendly use.

17. **Do not start a long-running server or download a huge model without asking if the environment or action requires user confirmation.**

18. **At the end of every milestone**, report: implemented features, files changed, tests run and results, known limitations, and the next milestone.

19. **\*\*Use modern, maintainable C++\*\*.** Prefer RAII, value semantics, standard containers, and clear ownership. Use smart pointers only where ownership requires them; avoid raw owning pointers, manual `new`/`delete`, and undefined behavior.

20. **\*\*Use a real C++ build system\*\*.** Use CMake with a documented minimum version, explicit targets, and reproducible configure/build/test commands. Do not rely on IDE-only project settings.

21. **\*\*Make compiler diagnostics part of quality control\*\*.** Enable strong warnings for supported compilers, keep warnings introduced by the project resolved, and use AddressSanitizer/UndefinedBehaviorSanitizer where supported during development.

22. **\*\*Keep platform-specific code behind interfaces\*\*.** The CPU path must build and work without GPU SDKs. GPU dependencies must be optional and clearly detected at configure time.



### Definition of “from scratch”



For this project, “from scratch” means implementing the engine's own model-loading, tensor execution/inference flow, generation loop, memory management policies, scheduling, and API. It does **not** mean writing every low-level numerical primitive or operating-system interface without dependencies.



Allowed, subject to license review:

- the C++ standard library and well-maintained general-purpose libraries for errors, serialization, logging, command-line parsing, HTTP, and testing.

- Documented CPU math libraries or platform APIs if their role is explicit.

- GPU APIs and shader/compiler toolchains such as Vulkan, DirectML, or platform-supported compute APIs, provided the engine owns the model execution path and does not delegate inference to Ollama/llama.cpp.

- Existing tokenizer libraries only if the dependency and supported tokenizer behavior are documented. A tokenizer implementation can later be replaced if necessary.

- Public specifications, papers, and reference documentation.



Not allowed as the actual inference runtime:

- Ollama.

- llama.cpp or a wrapper around it.

- A remote hosted model API.

- A hidden Python/PyTorch/Transformers inference subprocess presented as the native engine.

- A third-party inference server doing the generation behind the scenes.



A temporary prototype may use a clearly labeled reference implementation for numerical comparison only, but the released engine's inference path must be its own. Any exception must be proposed and approved explicitly.



---



## 1. Vision and non-goals



### 1.1 Vision



Create a local, inspectable, cross-platform inference engine that gives Kasalix AI Chat direct control over model loading, generation, memory use, inference settings, streaming, cancellation, performance metrics, and eventually multiple input/output modalities.



The engine should be useful as a standalone local service and as a backend component for Kasalix.



### 1.2 Primary goals



- Load at least one supported open model format and execute genuine inference.

- Produce correct token-by-token generation from a real model.

- Start with a narrow, testable model scope rather than claiming universal compatibility.

- Provide a stable API suitable for a Python server.

- Work on CPU before requiring GPU acceleration.

- Add GPU backends only after correctness is established.

- Support quantized weights as the implementation matures.

- Expose settings directly and explain unsupported settings.

- Benchmark against Ollama fairly, using the same model, hardware, prompt, output length, and comparable settings.

- Grow through semantically meaningful releases from `1.0.0` to `10.0.0`.

- Keep core inference, application orchestration, and optional multimodal subsystems separate.



### 1.3 Non-goals for the first release



- Training a foundation model.

- Fine-tuning models.

- Supporting every model architecture.

- Competing with mature engines on every GPU backend immediately.

- Reimplementing an entire deep-learning research framework.

- Requiring the Kasalix UI to run the engine.

- Claiming that C++ itself makes inference faster.

- Supporting arbitrary audio, image, video, or speech models before text inference is reliable.



### 1.4 Success criteria



The project is successful when it can:

1. Load a documented supported model without Ollama or llama.cpp.

2. Tokenize a prompt correctly for that model.

3. execute the model's forward pass and sample output tokens;

4. decode and stream a coherent response;

5. stop generation on request;

6. report timing, memory, backend, and errors accurately;

7. expose its features through a documented local API;

8. pass correctness tests and reproducible benchmarks;

9. be integrated with Kasalix without coupling the Python server to internal engine code.



---



## 2. Proposed technology and architecture



### 2.1 Default implementation choice



- **Engine:** C++ (use the repository's supported modern C++ standard, preferably C++20 when toolchain compatibility allows).

- **First compute backend:** CPU.

- **Initial model scope:** one clearly documented decoder-only transformer architecture and one well-defined weight format.

- **Initial service interface:** local HTTP API with streaming.

- **Configuration:** a documented TOML or JSON file plus explicit command-line overrides.

- **Tests:** C++ unit/integration tests and small deterministic fixtures.

- **GPU:** separate backend abstraction; implement only after CPU correctness and profiling.

- **Kasalix integration:** Python server communicates with the engine over localhost HTTP or another documented IPC interface.



C++ is the required implementation language for the engine. Keep the core inference runtime in C++; do not introduce another implementation language without a concrete, documented need.



### 2.2 High-level architecture



```text

Kasalix Web / Desktop / Android clients

                  |

                  v

       Kasalix Python Server

       - user sessions and chat history

       - agent logic and tools

       - permissions and app settings

       - UI-facing API

                  |

          Local engine API

                  |

                  v

       Kasalix Inference Engine

       - request validation

       - model registry and lifecycle

       - tokenizer interface

       - prompt construction interface

       - inference scheduler

       - generation and sampling

       - cancellation and streaming

       - metrics and logs

                  |

                  v

          Execution backend

       - CPU tensor operations

       - later: GPU compute backend(s)

                  |

                  v

         Model files / tokenizer

```



The engine should not implement Kasalix's complete agent system. Tool orchestration, web search, project editing, and chat-history policy belong in the server. The engine provides reliable model inference and the capabilities needed to control it.



### 2.3 Internal module proposal



Use a structure appropriate to the actual language and build system, adapting names when needed:



```text

kasalix-engine/

  README.md

  LICENSE

  NOTICE.md

  CHANGELOG.md

  CMakeLists.txt

  CMakePresets.json (when useful)

  docs/

    architecture.md

    supported-models.md

    configuration.md

    api.md

    benchmarking.md

    security.md

    troubleshooting.md

    roadmap.md

  examples/

    config.example.toml

    request.json

  tests/

    fixtures/

    tokenizer/

    tensor/

    model/

    api/

    regression/

  src/

    main.cpp

    engine.cpp

    config/

    api/

    engine/

    model/

    tokenizer/

    tensor/

    ops/

    backend/

      cpu/

      gpu/

    generation/

    sampling/

    cache/

    scheduler/

    memory/

    metrics/

    logging/

    security/

```



Do not create empty modules for every future idea just to make the tree look complete. Add a module when the milestone needs it.



### 2.4 Key boundaries



**Model loader**

- Parses metadata and tensor descriptors.

- Validates architecture, dimensions, tensor names, types, and file ranges.

- Rejects corrupt or unsupported files safely.

- Does not silently reinterpret unknown metadata.



**Tokenizer**

- Maps text to token IDs and token IDs back to text.

- Loads the tokenizer metadata required by supported models.

- Handles special tokens, normalization, byte-level details, and end-of-sequence tokens as required by the specific tokenizer.

- Has round-trip and known-answer tests where applicable.



**Tensor and operation layer**

- Defines tensor shape, type, strides/layout as needed, and backend ownership.

- Implements only the operations required by the supported architecture.

- Checks shapes and rejects invalid dimensions instead of risking memory corruption.



**Model execution**

- Implements embedding lookup, normalization, attention, feed-forward/expert layers as appropriate, residual paths, positional encoding, and logits generation for the supported architecture.

- Keeps architecture-specific behavior separate from generic tensor operations.



**Generation**

- Implements greedy decoding first, then sampling options.

- Handles stop sequences, EOS, maximum output length, cancellation, and streaming.

- Keeps prompt evaluation and token generation timings separate.



**Backend**

- Owns device discovery, tensor placement, kernels, synchronization, and backend-specific errors.

- Reports the active backend and actual device.

- Never labels CPU execution as GPU execution.



**API**

- Validates requests and returns stable errors.

- Does not expose unsafe internal memory handles.

- Supports health, model discovery, loading, generation, cancellation, and metrics as appropriate to each version.



---



## 3. Model format and architecture strategy



### 3.1 Do not start with “all models”



Model files can use different tensor layouts, quantization schemes, tokenizer rules, normalization variants, attention designs, and architecture-specific details. “Supports GGUF” is not the same as “supports every GGUF model.”



Choose a narrow initial target after inspecting available model files and public architecture documentation.



### 3.2 Format strategy



Choose and document one of these initial paths:



- **Path A: a small, simple supported format** for an initial reference model, where tensor names, dimensions, dtypes, and tokenizer metadata can be read unambiguously.

- **Path B: a limited GGUF reader** that supports only explicitly listed tensor types and metadata fields needed for the selected architecture.



If GGUF is selected:

- Implement metadata parsing and tensor indexing with bounds checks.

- Support only specific tensor data types initially.

- Document alignment, endianness assumptions, and supported quantization types.

- Reject unsupported quantization types with a useful error.

- Do not pretend that recognizing a quantization type means correctly decoding it.

- Add reference tests for tensor values and dequantization.

- Respect the GGUF format's license and specification terms.



Do not support Safetensors merely because it is popular. Choose formats based on the first model and implementation feasibility.



### 3.3 Initial model selection



Pick one model that is small enough to test and has:

- Public architecture documentation.

- Available weights and tokenizer files.

- A license permitting the intended use.

- A manageable architecture and tensor layout.

- A way to compare outputs with an established implementation.



Before using model weights, record the model's exact name/revision, source, license, file hashes, architecture, context length, vocabulary size, tensor dimensions, and tokenizer assets. Never bundle model weights in the source repository without a deliberate licensing and distribution decision.



### 3.4 Model capability manifest



Maintain a machine-readable manifest or equivalent documentation with fields such as:



```json

{

  "model_id": "example-model",

  "architecture": "explicitly-supported-architecture",

  "format": "explicitly-supported-format",

  "quantization": ["only-implemented-types"],

  "tokenizer": "explicitly-supported-tokenizer",

  "context_length": 0,

  "capabilities": {

    "text_input": true,

    "text_output": true,

    "image_input": false,

    "audio_input": false,

    "audio_output": false,

    "tool_calling": false

  }

}

```



The values above are illustrative; do not use placeholder zero dimensions in a real supported-model manifest. Capability declarations must be generated from validated model metadata and actual implementation support, not guessed.



---



## 4. API principles



The API may evolve before `1.0.0`, but breaking changes must be documented. Once a stable version is released, use versioned API routes or a compatibility policy.



### 4.1 Minimum endpoints



Implement endpoints only as the corresponding feature exists:



- `GET /health` — process health.

- `GET /v1/status` — active backend, device, loaded model, memory and capability status.

- `GET /v1/models` — models known to the engine and their support status.

- `POST /v1/models/load` — load a supported model.

- `POST /v1/models/unload` — unload the current model safely.

- `POST /v1/generate` — generate a response.

- `POST /v1/generate/stream` — stream generated text or structured events.

- `POST /v1/generate/{request_id}/cancel` — cancel a running request.

- `GET /v1/metrics` — process and inference metrics.

- `GET /v1/capabilities` — implemented features and supported settings.



Do not claim every route is available from the first commit. Introduce them when implemented and tested.



### 4.2 Generation request



A later stable generation request may resemble:



```json

{

  "model": "local-model-id",

  "prompt": "Explain what a transformer is.",

  "max_new_tokens": 128,

  "temperature": 0.7,

  "top_p": 0.9,

  "top_k": 40,

  "seed": 1234,

  "stream": true

}

```



This is an example schema, not a requirement to support every field immediately. Validate each parameter. Reject invalid ranges. A `seed` should provide reproducible sampling where the backend and operations permit it; document limitations.



### 4.3 Streaming



Use a documented protocol, such as Server-Sent Events (SSE), for streaming text and structured events. Include:

- Request ID.

- Token/text delta.

- Optional token ID when safe and useful.

- Finish reason.

- Usage and timing summary.

- Structured error events.

- Clear end-of-stream behavior.



Streaming must not leak hidden chain-of-thought or private internal reasoning. It should expose generated output and operational metadata only.



### 4.4 Errors



Use stable machine-readable error codes and human-readable messages. Distinguish:

- invalid request;

- unsupported architecture;

- unsupported format or quantization;

- tokenizer error;

- corrupt model file;

- insufficient memory;

- device/backend unavailable;

- model load failure;

- generation cancelled;

- context length exceeded;

- internal error.



Never return raw secrets, environment variables, private filesystem contents, or full sensitive paths unless explicitly configured for local debugging.



---



## 5. Configuration and settings design



A major reason for this project is direct control over engine behavior. Do not add settings that do nothing. Every setting must have a defined type, default, range, implementation status, and observable effect.



### 5.1 Settings groups



**Model**

- Model path or model ID.

- Architecture and format detected from files.

- Model load/unload behavior.

- Whether to keep a model resident after a request.

- Maximum supported context length for that model.



**Compute**

- Backend selection: `auto`, `cpu`, and only implemented GPU backends.

- CPU thread count.

- GPU/device selection where supported.

- CPU/GPU layer placement only where the architecture/backend supports it.

- Memory budget and allocation strategy where enforceable.

- Explicit fallback policy.



**Generation**

- Maximum new tokens.

- Temperature.

- Top-k and top-p where implemented.

- Repetition/frequency penalties only when correctly defined.

- Stop strings/sequences.

- Seed where deterministic behavior is feasible.

- EOS handling.



**Performance**

- Prompt-processing metrics.

- Generation tokens per second.

- Queue wait time.

- Model load time.

- Memory usage.

- Batch settings only after batching exists.

- KV-cache settings only after cache implementation exists.



**Service**

- Bind address and port.

- Local authentication option if the service can be exposed beyond loopback.

- Request limits.

- Idle timeout.

- Graceful shutdown.

- Logging verbosity.



### 5.2 Configuration rules



- Keep safe defaults.

- Validate settings at startup and per request.

- Explain settings that are unsupported by the active model/backend.

- Never silently ignore a requested setting.

- Distinguish `unsupported`, `not applicable`, and `invalid`.

- Avoid an API that accepts arbitrary settings without validation.

- Keep engine configuration separate from user chat history and UI preferences.



---



## 6. Testing and correctness strategy



### 6.1 Required test levels



**Unit tests**

- Metadata parser and bounds checking.

- Tensor shape and stride logic.

- Quantization/dequantization routines.

- Tokenizer known-answer cases.

- Sampling algorithms.

- Stop sequences and EOS handling.

- Configuration validation.

- Error mapping.



**Numerical tests**

- Compare tensor operations against a trusted reference on small known inputs.

- Define absolute/relative tolerances appropriate to the dtype.

- Test edge cases: zeros, negative values, extreme values, dimensions of one, and non-contiguous data if supported.

- Do not require bit-for-bit identity across different floating-point kernels unless that is an explicit supported guarantee.



**Integration tests**

- Load a small test model.

- Tokenize a prompt.

- Run a forward pass.

- Produce logits with valid dimensions and finite values.

- Generate at least one token.

- Decode output.

- Stream a response.

- Cancel a request.

- Unload and reload the model.

- Verify memory is released to the degree the operating system/runtime permits.



**Regression tests**

- Keep a set of fixed prompts and model revisions.

- Track output validity, token counts, errors, and performance.

- Avoid tests that require one exact natural-language answer unless decoding is deterministic and the test is intentionally narrow.



**Security and robustness tests**

- Malformed model headers.

- Truncated tensor files.

- Impossible dimensions and integer overflow attempts.

- Invalid API payloads.

- Oversized requests.

- Path traversal attempts in model paths.

- Cancellation and shutdown during generation.

- Multiple concurrent requests where concurrency is supported.



### 6.2 Correctness before speed



Do not begin serious optimization until:

- Tensor operations have reference tests.

- A supported model produces valid finite logits.

- Generation works repeatedly.

- Memory ownership and cancellation are safe.

- A baseline benchmark exists.



---



## 7. Benchmarking against Ollama



The first benchmark must not happen before the engine can produce a genuine response from its own inference path. Once that works, establish a reproducible comparison against Ollama.



### 7.1 Fair-comparison requirements



Use:

- The same exact model architecture and weight revision.

- The same quantization, where both runtimes support it.

- The same prompt text and input tokenization as far as possible.

- The same requested output length or comparable stopping conditions.

- The same hardware and power mode.

- No unrelated heavy workloads.

- Several warm-up runs and multiple measured runs.

- Both cold-start and warm-generation results.

- The same context length and batch conditions where possible.



If the two runtimes cannot use the same model file or quantization, label the comparison **not directly equivalent**. Do not hide the mismatch.



### 7.2 Metrics to collect



\| Metric | Definition |

\|---|---|

\| Model load time | Time from load request until ready |

\| Time to first token (TTFT) | Time from request start to first output token |

\| Prompt processing speed | Prompt tokens processed per second |

\| Generation speed | Output tokens generated per second after first token |

\| End-to-end latency | Full request duration |

\| Peak RAM | Peak host memory during the run |

\| Peak VRAM | Peak device memory, if measurable |

\| CPU utilization | Average/peak during inference |

\| GPU utilization | Average/peak when supported |

\| Failure rate | Failed requests / total requests |

\| Output validity | Whether generation completed and returned valid output |



Do not conflate prompt processing speed with token generation speed. Report medians and spread (for example, median and p90) when enough runs exist.



### 7.3 Benchmark procedure



1. Record OS, CPU, RAM, GPU, driver, engine build, Ollama version, and model hash.

2. Confirm Ollama can run the selected model.

3. Confirm Kasalix Engine can run that same model independently.

4. Run a correctness smoke test on each.

5. Warm up each runtime consistently.

6. Run repeated prompt-processing and generation tests.

7. Run a cold model-load test separately.

8. Alternate runtime order or repeat runs in both orders to reduce order bias.

9. Save raw results as CSV/JSON and publish the benchmark script.

10. Repeat after performance-related changes.



### 7.4 Suggested benchmark suite



Use a short suite rather than a single cherry-picked prompt:

- Short prompt, short answer.

- Long prompt, short answer.

- Short prompt, long answer.

- Multiple consecutive requests.

- A request near the supported context limit.

- Concurrent requests only once concurrency is implemented.

- Cold model load versus warm model already in memory.



Use a deterministic seed when supported, but compare performance rather than demanding identical text across runtimes.



### 7.5 Benchmark output format



```text

Date:

Operating system:

CPU:

RAM:

GPU:

Driver/runtime:

Kasalix Engine commit/build:

Ollama version:

Model ID and revision:

Weight format and quantization:

Context length:

Prompt tokens:

Output tokens:

Warm-up count:

Measured runs:



                     Kasalix Engine      Ollama

Model load time:

Median TTFT:

Median prompt tokens/s:

Median generation tokens/s:

Median end-to-end latency:

Peak RAM:

Peak VRAM:

Failures:

Comparison notes:

```



### 7.6 Performance acceptance



Do not promise to beat Ollama at the start. Initial goals are:

1. Correctness and reliability.

2. Honest, reproducible measurements.

3. Identify where the engine is slower and why.

4. Improve specific bottlenecks.

5. Set performance targets only after a trustworthy baseline exists.



---



## 8. Release roadmap: 1.0.0 to 10.0.0



Version numbers describe release milestones, not guaranteed calendar dates. Every release must have a tagged changelog and tests. If a milestone is too large, split it into patch/minor releases instead of skipping correctness checks.



# Version 1.0.0 — Minimal working text inference



**Goal:** A minimal engine that can load one supported model and generate a real response independently.



Scope:

- C++ project/build setup using CMake, a documented C++ standard, and compiler-specific options.

- Model format reader for the selected subset.

- Tokenizer support for the selected model.

- Minimal tensor representation.

- Required CPU tensor operations.

- One decoder-only transformer architecture.

- Greedy decoding.

- EOS and maximum-token stopping.

- CLI command to load a model and prompt it.

- Clear unsupported-model errors.

- Unit tests and one end-to-end smoke test.

- Documentation listing the exact supported model and limitations.



Acceptance criteria:

- Builds on the primary development OS.

- Loads the documented test model.

- Produces finite logits.

- Generates non-empty output from actual model inference.

- Repeated runs do not crash.

- Does not call Ollama, llama.cpp, or a remote model API.

- Does not claim GPU support.

- Documents known limitations.



**Benchmark gate:** Once 1.0.0 passes the end-to-end test, perform the first basic speed comparison with Ollama using the same model and hardware. Save raw results. Do not delay the first comparison until later releases.



# Version 2.0.0 — Stable generation and API



**Goal:** Make the engine usable by other applications.



Scope:

- Local HTTP service.

- Health and status endpoints.

- Model discovery and load/unload API.

- Text generation API.

- Streaming response.

- Cancellation.

- Configurable generation parameters that are implemented.

- Structured errors.

- Graceful shutdown.

- Python client/example integration.

- API documentation and integration tests.



Acceptance criteria:

- A small external Python script can send a prompt and receive a real response.

- Streaming works without corrupting Unicode text.

- Cancellation stops work safely.

- Invalid requests return structured errors.

- Engine can run independently of the Kasalix UI.



# Version 3.0.0 — Runtime configuration and observability



**Goal:** Expose meaningful controls that Kasalix can use.



Scope:

- Validated configuration file.

- Runtime status and capability endpoints.

- Model load time, prompt-processing time, generation time, token counts, and memory metrics where measurable.

- CPU thread configuration.

- Configurable memory/idle policies where implemented.

- Clear distinction between requested and active settings.

- Better logs and actionable errors.

- Stable configuration schema and migration notes.



Acceptance criteria:

- Each exposed setting is documented and has a test.

- Unsupported settings are rejected or reported as unsupported.

- Status output identifies the active backend truthfully.

- Benchmark output can be generated automatically.



# Version 4.0.0 — Quantization and memory efficiency



**Goal:** Run supported models with lower memory requirements.



Scope:

- Select quantization types based on actual demand and format documentation.

- Implement dequantization and/or optimized kernels for selected types.

- Validate tensor scales, block sizes, layouts, and edge cases.

- Report model memory estimates and actual measured memory where available.

- Reduce unnecessary tensor copies.

- Add allocation profiling and memory regression tests.

- Keep full-precision or simpler supported types as correctness references.



Acceptance criteria:

- Each quantization type has reference tests.

- Unsupported types fail clearly.

- Output quality and performance are measured against a reference.

- Memory improvements are reported with a reproducible method.



# Version 5.0.0 — KV cache and longer contexts



**Goal:** Avoid recomputing prior tokens unnecessarily and make repeated generation more efficient.



Scope:

- Implement a correct key/value cache for the supported architecture.

- Track cache shape, dtype, device, and memory usage.

- Correctly handle position indices and context boundaries.

- Add cache reset and per-request lifecycle rules.

- Add configurable cache limits where safe.

- Add tests comparing cached and uncached logits within defined tolerances.

- Measure long-prompt generation improvements.



Acceptance criteria:

- Cached and uncached inference are numerically consistent within documented tolerances.

- No tokens leak between separate requests.

- Cache memory is bounded by documented policies.

- Context-limit errors are clear.



# Version 6.0.0 — GPU acceleration



**Goal:** Add a real, tested GPU backend without breaking CPU inference.



Scope:

- Review hardware and supported API options before choosing the backend.

- Establish a backend abstraction with explicit device capabilities.

- Implement GPU tensor operations required by the selected architecture.

- Add CPU/GPU correctness comparisons.

- Implement device memory tracking and safe allocation failure handling.

- Add device selection and explicit fallback policy.

- Benchmark prompt processing and generation separately.

- Keep CPU backend usable if GPU support is unavailable.



Platform guidance:

- Do not assume the AMD RX 7800 XT supports CUDA.

- Investigate the available AMD/Windows stack and cross-platform options based on current toolchain support.

- Vulkan, DirectML, ROCm, or other options must be evaluated for the actual operating system and deployment targets.

- Do not promise support for every platform until tested on it.



Acceptance criteria:

- Status confirms the actual GPU backend and device.

- A supported model can generate a response on the GPU.

- CPU and GPU results are numerically plausible and within defined tolerances.

- GPU failures do not silently masquerade as successful GPU execution.

- Performance results include device and driver details.



# Version 7.0.0 — Performance, batching, and scheduling



**Goal:** Improve throughput and responsiveness for realistic local use.



Scope:

- Profile all major stages.

- Optimize hot tensor operations.

- Reduce unnecessary allocations and data movement.

- Add request queue limits and fairness.

- Implement batching only where it provides a measurable benefit.

- Add safe scheduling for concurrent requests.

- Add backpressure and cancellation handling.

- Prevent one long request from exhausting all resources without policy controls.

- Re-run the Ollama benchmark suite.



Acceptance criteria:

- No optimization lands without correctness tests.

- Concurrency tests show no cross-request cache/state leakage.

- Throughput and latency are reported separately.

- Benchmark data includes enough repeated runs to avoid cherry-picked results.



# Version 8.0.0 — Mixture-of-Experts and advanced model support



**Goal:** Extend the model architecture support beyond the initial dense model.



Scope:

- Select a specific MoE architecture and document its routing design.

- Implement router computation, expert selection, and mixture combination correctly.

- Add expert tensor indexing and memory accounting.

- Explore expert placement and CPU/GPU offloading only after basic correctness.

- Measure expert access, memory transfer, and routing overhead.

- Implement additional architectures only when each has dedicated tests and documentation.

- Do not claim universal MoE support.



Acceptance criteria:

- A named supported MoE model produces real responses.

- Router and expert operations have numerical tests.

- Any offloading policy is observable and benchmarked.

- Tests cover experts that are selected and not selected.

- Unsupported MoE variants are rejected clearly.



# Version 9.0.0 — Multimodal inputs and outputs



**Goal:** Add modality support through explicit model and capability interfaces.



This release is a collection of separately scoped features. Do not attempt to implement every modality at once. Select the first modality based on available models, hardware, and integration needs.



Potential stages:

- Image input for models with vision encoders/projectors.

- Audio input for a specific supported speech/audio model.

- Audio output through a compatible speech-generation model.

- Structured outputs, including validated JSON and tool-call payloads.

- Optional video input only if a defined model and sampling strategy are supported.



Scope and requirements:

- A modality needs its own preprocessing and validation pipeline.

- Image support includes decoding, resizing/cropping as required by the model, and image tensor preparation.

- Audio support includes documented sample rates, channel layouts, segmentation, and preprocessing.

- Output modality support requires a compatible decoder/vocoder or other required components.

- Capability discovery must report what the loaded model can actually do.

- Text-only models must not claim vision or audio support.

- Media processing must enforce size limits and avoid unsafe file parsing.



Acceptance criteria:

- Each modality has at least one named, licensed test model.

- End-to-end tests verify genuine input/output.

- Unsupported input types fail clearly.

- Memory and latency metrics are recorded separately by modality.



# Version 10.0.0 — Production-grade Kasalix engine



**Goal:** A stable, documented, independently runnable engine suitable for integration into Kasalix AI Chat.



Scope:

- Stable API and configuration contracts.

- Supported model/format/backend matrix.

- Model lifecycle and failure recovery.

- Secure local service defaults.

- Optional authentication when binding beyond loopback.

- Request limits, timeouts, cancellation, and graceful shutdown.

- Robust model file validation.

- Installation and upgrade instructions.

- Reproducible benchmark suite against Ollama.

- Performance and memory profiles across supported hardware.

- Versioning and migration policy.

- License and third-party notices.

- Logs and diagnostics that do not expose secrets.

- CI tests for supported platforms where available.

- Clear feature maturity labels: stable, experimental, unsupported.



Acceptance criteria:

- A clean installation can follow documented steps to load a supported model and generate a response.

- The engine does not require Ollama or llama.cpp.

- A Kasalix server integration can configure, start, inspect, and call the engine through documented interfaces.

- All advertised features are covered by tests or explicit manual verification.

- Benchmark claims can be reproduced.

- Known limitations and model licenses are documented.



---



## 9. Cross-version quality gates



Every milestone must satisfy the relevant gates before it is called complete.



### Build and quality

- C++ formatting (for example, clang-format) and static-analysis/lint checks pass where configured.

- No unexplained compiler warnings in newly written code.

- Tests pass on the primary development platform.

- Errors are actionable and documented.

- No hard-coded local paths or developer-specific secrets.

- Dependencies are pinned or constrained sensibly and reviewed; CMake configuration is reproducible.



### Model correctness

- Architecture and tensor shapes validated.

- Tokenizer behavior verified for the selected model.

- Non-finite values detected and reported.

- EOS, stop conditions, and maximum output length work.

- No prompt/cache state leaks across requests.

- Model limitations are reflected in API capabilities.



### Performance

- Baseline exists before optimization.

- Results identify hardware, software versions, model revision, quantization, and workload.

- Warm-up and repeated-run policy is documented.

- Prompt processing and generation speed are separate metrics.

- Failed or incomplete runs are not discarded without explanation.



### Security and reliability

- Model files are treated as untrusted input.

- File lengths and tensor dimensions are validated before allocation.

- Network bind defaults to loopback unless there is an explicit reason otherwise.

- Requests have size and time limits.

- Cancellation and shutdown are tested.

- Logs avoid secrets and unnecessary personal data.



---



## 10. Project management and agent workflow



For each milestone:



1. Inspect repository status, source tree, build files, existing tests, and current engine behavior.

2. Summarize relevant findings in `docs/current-state.md`.

3. Write a milestone-specific plan with files/modules, dependencies, risks, and acceptance tests.

4. Implement the smallest vertical slice that can run end-to-end.

5. Build and test it before expanding scope.

6. Compare outputs with reference calculations or a trusted runtime when applicable.

7. Add or update documentation and changelog.

8. Run formatting, linting, unit tests, integration tests, and smoke tests.

9. Report results truthfully, including anything not implemented.

10. Proceed to the next milestone only when the current acceptance criteria are met.



### When blocked



- Do not invent APIs or assume a dependency supports a feature.

- Check current local dependency versions and official documentation where needed.

- Prefer a smaller working feature over an untested large abstraction.

- If hardware acceleration is unavailable, finish and test the CPU path rather than faking GPU support.

- If a model format is too complex, reduce the supported subset and document it.

- If the plan is infeasible, explain the exact blocker and propose the smallest viable adjustment.



### Git and release discipline



- Do not delete or overwrite existing user work without inspection.

- Create a branch or checkpoint before major restructuring when Git is available.

- Use meaningful commits if requested or if the repository workflow expects them.

- Do not tag a version before its acceptance criteria pass.

- Maintain `CHANGELOG.md` and `docs/roadmap.md`.

- Mark unfinished roadmap items as planned, not implemented.



---



## 11. Initial task: begin with Version 1.0.0



Do not implement Versions 2.0.0–10.0.0 yet.



### Step A — Inspect

- Inspect the repository, current engine, existing dependencies, current Ollama/llama.cpp references, and build setup.

- Identify what is genuinely reusable and what must be replaced.

- Do not assume the current engine language or runtime without verifying it.



### Step B — Decide the first target

Produce a short design note identifying:

- Implementation language and rationale.

- First model architecture.

- First model format and tensor types.

- Tokenizer requirements.

- CPU execution approach.

- Model license and source.

- Required tensor operations.

- How correctness will be checked against a reference.

- Estimated memory needs and test hardware.

- Known technical risks.



The reference runtime may be used for comparison, but not for the engine's actual generation path.



### Step C — Implement the smallest real inference path

Implement enough of the loader, tokenizer, tensor operations, model forward pass, and generation loop to run one actual model. Prefer a small model and CPU correctness over premature GPU optimization.



### Step D — Prove it works

Add a smoke test and a command such as:



```bash

kasalix-engine run --model PATH_TO_SUPPORTED_MODEL --prompt "Explain what a CPU does."

```



The exact CLI syntax may change, but it must be documented and must invoke the native inference path.



### Step E — Benchmark against Ollama

Only after Step D succeeds:

- Run the same model or the closest technically equivalent version in Ollama.

- Use identical prompts and comparable output lengths.

- Record model load time, time to first token, prompt tokens/s, generation tokens/s, RAM/VRAM, and failures.

- Save the raw benchmark data.

- Explicitly state differences that prevent an apples-to-apples comparison.



### Step F — Report and stop

Provide:

- What works.

- What does not work yet.

- Exact commands to build and run.

- Tests run and results.

- Benchmark results if the comparison completed.

- Files changed.

- The next smallest step toward Version 1.0.0 acceptance.



Do not move on to Version 2.0.0 until Version 1.0.0's acceptance criteria are met.



---



## 12. Final principle



The purpose is not to recreate every feature of Ollama immediately or to prove that C++ is inherently faster than Python. The purpose is to build a trustworthy inference runtime that Kasalix controls directly.



**Correctness first. Measured performance second. Broader architecture and modality support afterward.**



Every release should make the engine more capable without sacrificing transparency, reproducibility, or maintainability.
