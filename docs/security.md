# Security (1.0.0)

1.0.0 is an offline CLI: it binds no socket, opens no network connection, and never executes code
from a model file. `grep` for `socket`, `connect`, `curl` or `system(` in `src/` finds nothing.
The only external process in the repository is the Python benchmark/parity tooling, which talks to a
local Ollama daemon explicitly for comparison.

## Threat model

A model file, prompt file and prompt text are **untrusted input**. The engine's job is to reject
malformed input with a documented error instead of reading out of bounds, allocating absurd amounts
of memory, or executing anything.

### Model files are untrusted

All checks happen before any buffer is sized or read:

| Input | Validation |
|---|---|
| file magic / version | must be `GGUF` v2 or v3, else `unsupported_format` |
| metadata count | bounded by remaining file bytes; strings must be readable, else `corrupt_model` |
| tensor count | bounded by remaining file bytes |
| tensor offsets/lengths | must fit inside the file (`offset + length` overflow-checked) |
| tensor dimensions | positive, product-checked against int64 overflow and against the actual data size |
| dtype | must be F32/F16/Q8_0, else `unsupported_quantization` (a recognized type name alone does not imply it is decoded) |
| architecture/dims | cross-checked against the `llama` schema (head counts divide, RoPE dims even, context > 0) |
| token ids in a prompt | range-checked against the vocabulary before use |

Malformed files are covered by dedicated fixtures: `tests/fixtures/tiny-llama/bad-magic.gguf`,
`truncated.gguf`, `truncated-tensor.gguf`, `bad-dims.gguf`, `unsupported-arch.gguf`,
`unsupported-quant.gguf`, each with a negative test case.

### Limits

- Prompt from `--prompt-file` or stdin: max 8 MiB (`invalid_request` beyond that).
- `--max-new-tokens`: 1 … 1,000,000 and bounded by the model context.
- `--threads`: 1 … 1024.
- Prompts longer than the model context fail with `context_length_exceeded` before any forward pass.
- `ForwardPass` grows its activation buffers to the model context only; a prompt cannot make it
  allocate more than `context_length × hidden` floats.

### Path handling

The engine is a local CLI, so `--model` and `--prompt-file` are paths the invoking user chose
deliberately; there is no path from a remote party into them, and no directory walking or globbing.
They are opened read-only. There is no `..` resolution problem to exploit because no caller supplies
a path inside a restricted root. The 2.0.0 HTTP API will have to re-apply this reasoning: model ids
must be resolved against a configured model directory, never passed through as raw paths.

### Secrets and logs

- The engine never reads environment variables for credentials, and there is no authentication
  surface in 1.0.0.
- Log lines carry model metadata, timings and counts; they do not dump prompt contents at normal
  verbosity (prompt/token text appears only in the command's own output or under `--verbose`).
- Errors print a code and a message; file paths in messages are the ones the user supplied.
- `results/` reports record the environment (OS, CPU, versions, model hash); no tokens, no
  environment variables, no user data.

### Dependencies

Zero third-party runtime dependencies: C++20 standard library plus `Threads` and Windows `psapi`.
No package manager is used at build time, so there is no supply-chain surface to audit for the
engine itself. Development-time Python dependencies (`numpy`, `tokenizers`) are used only by
`tools/` and are not linked into or invoked by the engine. See `NOTICE.md`.

### What 1.0.0 does *not* claim

- No sandbox for the process itself (it is a local tool running as the invoking user).
- No network authentication, because there is no network interface.
- No guarantee against malicious-but-well-formed model files beyond the checks above (e.g. a file
  that is valid GGUF but describes nonsense weights will simply produce nonsense text).

2.0.0 (HTTP service) will add: loopback-only binding by default, request body size limits, timeouts,
and an explicit reason for any configuration that binds beyond loopback.
