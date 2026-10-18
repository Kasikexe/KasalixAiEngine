# Security (2.0.0)

`run` and `inspect` are offline: they open no network connection and never execute code from a
model file. `serve` binds **one loopback socket** and nothing else — inference itself never touches
the network. The only outbound network code in `src/` is the HTTP server in `api/server.cpp`, and
the only external process in the repository is the Python benchmark/parity tooling, which talks to
a local Ollama daemon explicitly for comparison.

## The HTTP API has no authentication

This is the single most important fact about 2.0.0, and it drives the whole service posture:

- The bind default is `127.0.0.1`. Any other `--host` is refused unless `--allow-remote` is passed,
  and the act of allowing it logs a warning that the API is unauthenticated.
- There is no login, token, cookie, CORS policy or TLS in 2.0.0: anything that can reach the port
  can generate and load models. Exposing it beyond loopback means fronting it with your own reverse
  proxy, authentication and TLS — otherwise don't pass `--allow-remote`.
- API authentication belongs to 10.0.0; until then the honest configuration is loopback only.

Request handling follows the same untrusted-input rule as model files:

| Input | Validation |
|---|---|
| request body size | `--max-body-bytes` (default 64 KiB); larger bodies are refused with `413` before parsing, and the transport hard-caps near 4× that so a huge payload is never buffered |
| prompt size | at most 8 MiB, the same limit as `--prompt-file` |
| JSON structure | strict reader: bounded nesting depth, bounded document size, malformed input rejected with a position — never partially applied |
| field types / ranges | unknown fields are rejected; integers, booleans and strings are checked, and sampling values are range-checked exactly as on the CLI |
| prompt vs context | `prompt_tokens + max_new_tokens` is checked against the loaded model **before** any forward pass (`context_length_exceeded`) |
| request id | `[A-Za-z0-9._-]{1,64}` only — it also becomes part of the cancel route, so no path traversal or injection is possible |
| routing | exact routes and methods; a wrong method returns `405` with `Allow`, an unknown route `404` |
| concurrency | a single generation slot: a second request gets `429 busy` instead of stacking work on the process |

### Model paths over the API

`/v1/models/load` accepts either a **registry id** — an entry from the operator-configured
`--model-dir`, never a client-invented string — or an explicit path that the operator (or a local
client) supplies. The server never composes a path from client-controlled segments inside a
restricted root, never writes to the model directory, and opens files read-only. Registry support
status is decided by the same loader the CLI uses, so an unsupported file is reported with its
code rather than attempted blind.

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

- The engine never reads environment variables for credentials, holds no credentials, and has no
  secret material to leak; the API is unauthenticated (above), so there is no token to protect or
  leak in a log line.
- Log lines carry model metadata, timings, request ids, cancellations and counts; they do not dump
  prompt or completion contents (prompt/token text appears only in the command's own output or
  under `--verbose` on the CLI).
- Errors print a code and a message; file paths in messages are the ones the user supplied.
- `results/` reports record the environment (OS, CPU, versions, model hash); no tokens, no
  environment variables, no user data.

### Dependencies

One vendored runtime dependency: `cpp-httplib` 0.18.7 (MIT) as a single pinned header under
`third_party/cpp-httplib/` — no package manager, no build-time network access, and the version is
recorded in `NOTICE.md` so it can be re-audited. The transport code does no inference and makes no
outbound requests. Development-time Python dependencies (`numpy`, `tokenizers`) are used only by
`tools/` and are not linked into or invoked by the engine.

### What this version does *not* claim

- No sandbox for the process itself (it is a local tool running as the invoking user).
- No API authentication or TLS — the mitigation is the loopback-only bind, not a security layer
  that doesn't exist (10.0.0).
- No protection against a *local* client that shares your user account: anything on the machine can
  call `127.0.0.1:8086` while the server runs.
- No guarantee against malicious-but-well-formed model files beyond the checks above (e.g. a file
  that is valid GGUF but describes nonsense weights will simply produce nonsense text).
- `--allow-remote` does not make a remote deployment safe; it only lets you deliberately reach a
  reverse proxy or a trusted network segment.
