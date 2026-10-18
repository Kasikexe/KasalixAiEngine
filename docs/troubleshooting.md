# Troubleshooting (2.0.0)

Errors are printed to stderr as `error[<code>]: <message>` on the CLI, and over HTTP as
`{"error": {"code": …, "message": …, "request_id": …}}` with an HTTP status; the codes are
listed in [`configuration.md`](configuration.md) and [`api.md`](api.md) together with the process
exit status and the status-code mapping.

## Build

**`g++: command not found` / CMake picks a compiler that cannot link.**
This project's primary toolchain is MSYS2 UCRT64 (MinGW g++). Put it on `PATH` before configuring:

```bash
export PATH=/c/msys64/ucrt64/bin:$PATH   # Git Bash / MSYS2
cmake -S . -B build/strict -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DKASALIX_WARNINGS_AS_ERRORS=ON \
  -DKASALIX_MODEL_PATH=models/SmolLM2-135M-Instruct-Q8_0.gguf
cmake --build build/strict
```

If CMake cached a broken compiler, delete the build directory rather than re-using it.

**`KASALIX_SANITIZE was requested but this toolchain has no ASan/UBSan runtime; building without
sanitizers`.**
MinGW-w64 ships GCC without the AddressSanitizer/UndefinedBehaviorSanitizer runtime, so
`-DKASALIX_SANITIZE=ON` degrades to a normal Debug build instead of failing at link time. Where a
toolchain does provide them (Linux GCC/Clang), the same option enables `-fsanitize=address,undefined`.
No sanitizer coverage is claimed on this machine; the recorded mitigation is the negative test suite
(malformed GGUF headers, truncated files, impossible dimensions, invalid prompts, cancellation), and
the gap stays open until a toolchain with the runtime is available.

## Model loading

| Symptom | Cause and fix |
|---|---|
| `error[unsupported_architecture]` | `general.architecture` is not `llama`. Only `llama` is supported — see `docs/supported-models.md`. |
| `error[unsupported_quantization]` | The file uses tensor types other than F32/F16/Q8_0 (Q4_K, Q5_0, etc.). Re-quantize to Q8_0 or F16, or wait for the version that implements that type. |
| `error[unsupported_format]` | Not a GGUF file, or a GGUF version newer than v3. |
| `error[corrupt_model]` | Truncated file, bad offsets, impossible dimensions, or missing metadata. Re-download and check the SHA-256. |
| `error[model_load_failure]` | A required tensor is missing or has an unexpected shape for the architecture — usually a partially converted file. |
| `error[io_error]` | File not found or unreadable. Paths are resolved by your shell, not by the engine. |

**"supports GGUF" does not mean "supports every GGUF file".** The engine reports what it detected
(`inspect --json`) and refuses the rest.

## Running

**`error[invalid_request]: option '--threads' must be between 1 and 1024, got 0`.**
The engine has no "auto" value for `--threads`; omit the flag for hardware concurrency (the benchmark
script resolves `0` to the CPU count before it calls the engine).

**`error[context_length_exceeded]`.** Prompt + requested output exceed the model's context (8192 for
the supported model). Shorten the prompt or lower `--context`/`--max-new-tokens`.

**`error[tokenizer_error]: model tokenizer has no '<|im_start|>' token; chat prompting requires ChatML
control tokens`.** `--chat` was used on a model without ChatML control tokens. Drop `--chat` for raw
completion, or use a supported instruct model.

**`[warn] tokenizer omits 21 byte value(s) with no single-byte token`.**
Expected for this vocabulary: 21 byte values have no single-byte representation, so such bytes are
dropped during encoding exactly as the reference tokenizer does. English prompts are unaffected.

**Output stops immediately (`finish_reason: eos`, `generated_tokens: 0`).**
The model decided the first token was the end-of-sequence token. With `--chat` this usually means the
prompt was not framed as a conversation; without `--chat` a raw completion prompt such as
`"The capital of France is"` works better than a question.

**Generation is slow, and gets slower as output grows.**
Expected in 1.0.0: there is no KV cache, so each generated token re-runs the entire sequence.
Numbers are in `docs/benchmarking.md`. KV cache is Version 5.0.0.

**Ollama benchmark prompt speeds look too good.**
Ollama/llama.cpp reuses a cached prompt prefix across identical requests. `tools/benchmark.py`
unloads the model before every measured request for this reason; if you measure Ollama manually,
do the same or you will compare a cache hit against a cold run.

**`ollama create ... -f models/Modelfile` fails with `Error: 400 Bad Request: invalid model name`.**
Misleading message: the real problem is the `FROM` path. Ollama resolves it on the server side, so
`FROM ./models/...` does not resolve from your shell's working directory. Use
`ollama create local/smollm2:q8 -f models/Modelfile.abs` (absolute Windows path), or write your own
Modelfile with an absolute path. See `models/README.md`.

**Engine output differs from Ollama after a few tokens.**
Known and documented: different floating-point accumulation (float32 blocks vs int32/quantized
activations) can flip greedy near-ties. The first token always matched in the recorded parity run;
continuations stay coherent. See `docs/benchmarking.md`.

**Output is repetitive or nonsensical with a long prompt (development note).**
This was the symptom that uncovered a real bug: rotating Hugging Face's half-split RoPE pairs instead
of llama.cpp's adjacent `(2i, 2i+1)` pairs corrupts attention as positions grow — short prompts look
fine, long prompts degrade. `tests/tensor/ops_test.cpp` pins the layout; do not "fix" it back to
half-split.

## HTTP API (`serve`)

**`error[invalid_request]: refusing to bind 0.0.0.0: the API has no authentication in 2.0.0 …`.**
The server is loopback-only unless you opt in. Either keep `127.0.0.1`, or pass `--allow-remote`
deliberately **and** front it with your own reverse proxy and authentication — see
`docs/security.md`. There is no credential system to enable.

**`error[backend_unavailable]: cannot bind 127.0.0.1:8086` (exit 3).**
The port is already taken — another `serve`, or an unrelated process. Use `--port 0` to let the OS
pick a free port (the startup line prints the port that was actually bound) or free the port.

**Client reports "connection refused".** The server never started, already exited, or is on a
different port. Check the startup line `API listening on http://127.0.0.1:<port>`; with `--port 0`
the OS chooses the port, so read it from that line instead of assuming 8086. A bind error above is
the other common cause.

**`409 model_not_loaded`.** `serve` was started without `--model` and no `/v1/models/load` has
succeeded yet. Load one by registry id (from `--model-dir`) or by explicit path.

**`429 busy` with `Retry-After: 1`.** Another generation is running: 2.0.0 serves exactly one
request at a time by design (batching and fair scheduling are 7.0.0), so your request was refused
immediately rather than queued invisibly. Retry; this is not a crash. `load`/`unload` return the
same status while a generation runs, so a model cannot be freed underneath an active forward pass.

**`404 not_found` from the cancel endpoint.** That request id is not in flight: it never existed,
already finished, or was mistyped. Ids are echoed in every response and in the stream's `meta`
event; cancel a streaming request by the id you supplied (`X-Request-Id` or `request_id`).

**The stream ends without a `done` event.** The connection dropped (proxy timeout, network blip, or
the process was killed). The server treats a failed write as "client is gone" and cancels that
generation instead of computing tokens nobody will read. A healthy stream always ends with exactly
one terminal `done` or `error` event.

**Ctrl+C during `serve` stops mid-run.** Expected: it stops accepting new connections, lets the
in-flight request finish (or cancels it), releases the model and exits `0`. A response reporting
`finish_reason: "cancelled"` plus an incremented `requests.cancelled` counter is graceful shutdown
working, not a failure.

**`[warn] --seed has no effect while --temperature` is 0.**
Intentional: temperature 0 is exact greedy decoding, so a seed would do nothing; the output reports
`seed_used: -1`. Set `--temperature` above 0 to sample.

**The Python API tests are missing from `ctest`.** They need `python3` at *configure* time:
`find_package(Python3)` prints `Python3 not found: the HTTP API integration test is disabled` and
CMake skips `api_integration`/`api_real_model`. Re-run `cmake .` with Python 3 on PATH.

## Tests

- `ctest --test-dir build/strict --output-on-failure` — all green (8 entries).
- Two tests only exist when CMake is configured with `-DKASALIX_MODEL_PATH=...`:
  `real_model_smoke` (CLI) and `api_real_model` (the HTTP API against real weights, including
  `examples/api_client.py` as an external consumer). Without it the suite is 6 entries: unit,
  4 CLI, `api_integration`.
- Regenerate fixtures only if you change them:
  `python tools/make_tiny_fixture.py` (synthetic GGUF + NumPy reference logits) and
  `python tools/make_smollm2_tokenizer_fixture.py path/to/tokenizer.json` (needs the `tokenizers`
  Python package; the committed fixture means contributors do not need it).
