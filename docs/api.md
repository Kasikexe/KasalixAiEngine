# HTTP API (Version 2.0.0)

`kasalix-engine serve` runs a local HTTP API in front of the same engine the CLI uses. Every
response is JSON, every error carries a machine-readable code, and every number in this document is
produced by code that is executed by the test suite (`tests/api/api_integration.py` drives all of it
against a real server process).

The API is **CPU-only, loopback-only and unauthenticated**. See [Security](#security).

```bash
kasalix-engine serve --model models/SmolLM2-135M-Instruct-Q8_0.gguf
# Kasalix Engine 2.0.0 API listening on http://127.0.0.1:8086
```

- [Quick start](#quick-start)
- [Conventions](#conventions)
- [Endpoints](#endpoints)
- [Errors](#errors)
- [Streaming](#streaming)
- [Limits](#limits)
- [Concurrency and cancellation](#concurrency-and-cancellation)
- [Security](#security)
- [Clients](#clients)

## Quick start

```bash
# 1. start the server with a model preloaded (optional: --model-dir scans a directory)
kasalix-engine serve --model models/SmolLM2-135M-Instruct-Q8_0.gguf

# 2. ask a question
curl -s http://127.0.0.1:8086/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "What is the capital of France?", "chat": true, "max_new_tokens": 32}'

# 3. or stream it
curl -sN http://127.0.0.1:8086/v1/generate/stream \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "Write a haiku.", "chat": true, "max_new_tokens": 48}'
```

A ready-made client lives in [`examples/api_client.py`](../examples/api_client.py) (standard library
only):

```bash
python examples/api_client.py generate "Hello!" --chat --stream
python examples/api_client.py status
```

## Conventions

| Topic | Rule |
|---|---|
| Encoding | Request and response bodies are UTF-8 JSON. Responses use `Content-Type: application/json` (streams use `text/event-stream`). |
| Method | Routes are exact; a known path with the wrong method returns `405` with an `Allow` header. |
| Request id | Every generation gets an id. Supply one as `X-Request-Id: <id>` or as `"request_id"` in the body (both must agree if both are given); otherwise the server generates `req-<number>`. Ids match `[A-Za-z0-9._-]{1,64}` and are echoed in every response and stream event, and address the cancel endpoint. |
| Unknown fields | Rejected with `invalid_request`. A typo like `"temprature"` is an error, never a silently ignored setting. |
| Types | Numbers must be JSON numbers of the right kind: integers where integers are required (`"max_new_tokens": 4.0` is rejected), booleans where booleans are required. |
| Time | All timings are milliseconds; throughput is tokens per second. |
| Honesty | `backend` is always `"cpu"` and `gpu` is always `false`: the engine has no GPU backend. |

## Endpoints

| Route | Purpose |
|---|---|
| `GET /health` | liveness |
| `GET /v1/status` | engine, loaded model, in-flight request |
| `GET /v1/models` | registry of `*.gguf` files in `--model-dir` |
| `POST /v1/models/load` | load a model by registry id or path |
| `POST /v1/models/unload` | release the loaded model |
| `POST /v1/generate` | one completion, returned in full |
| `POST /v1/generate/stream` | one completion, streamed as Server-Sent Events |
| `POST /v1/generate/:request_id/cancel` | cancel an in-flight generation |
| `GET /v1/metrics` | counters and process memory |
| `GET /v1/capabilities` | what this build implements, generated from the code |

### `GET /health`

```json
{"status": "ok", "version": "2.0.0", "backend": "cpu", "uptime_ms": 1523.4}
```

### `GET /v1/status`

```json
{
  "version": "2.0.0",
  "backend": "cpu",
  "device": "host-cpu",
  "model": { "id": "SmolLM2-135M-Instruct-Q8_0", "architecture": "llama", "…": "…" },
  "in_flight": false,
  "active_request_id": null,
  "uptime_ms": 4210.7
}
```

`model` is `null` when nothing is loaded. The model object is the same shape returned by
`/v1/models/load` (see below); its `capabilities` block states `chat`, `text_input`, `text_output`
and the modalities the engine does **not** support (`image_input`, `audio_input`, `audio_output`,
`tool_calling`, `gpu` are all `false`).

### `GET /v1/models`

```json
{
  "object": "model.list",
  "model_dir_configured": true,
  "models": [
    {"id": "tiny-llama", "path": "/abs/path/tiny-llama.gguf", "supported": true,
     "loaded": true, "error": null},
    {"id": "unsupported-arch", "path": "/abs/path/unsupported-arch.gguf", "supported": false,
     "loaded": false, "error": {"code": "unsupported_architecture", "message": "…"}}
  ]
}
```

`supported` is measured, never inferred from a file name: every file is opened and its header and
configuration parsed with the same loader the engine uses. A file that fails is listed with its
error instead of being hidden. Without `--model-dir` the list is empty
(`model_dir_configured: false`).

### `POST /v1/models/load`

Request: `{"model": "<registry-id-or-path>"}` — the only accepted field.

Response `200`:

```json
{"object": "model.loaded", "id": "SmolLM2-135M-Instruct-Q8_0",
 "path": "/abs/path/SmolLM2-135M-Instruct-Q8_0.gguf", "model": { "…": "…" }}
```

Failures: `404 io_error` (no such file), `422 unsupported_architecture` / `unsupported_format` /
`unsupported_quantization` / `corrupt_model` / `tokenizer_error` / `model_load_failure`,
`429 busy` while a generation is running, `507 insufficient_memory`.

Only one model is loaded at a time; loading another replaces the current one (after the in-flight
request, if any, has finished — see [Concurrency](#concurrency-and-cancellation)).

### `POST /v1/models/unload`

Empty body (or `{}`). Response `200`:

```json
{"object": "model.unloaded", "unloaded": true}
```

`unloaded` is `false` when nothing was loaded. Generating afterwards fails with
`409 model_not_loaded`.

### `POST /v1/generate`

All fields except `prompt` are optional:

| Field | Type | Default | Accepted range |
|---|---|---|---|
| `prompt` | string | required | non-empty, at most `--max-prompt-bytes` (8 MiB) |
| `model` | string | loaded model | must name the loaded model (`409 model_not_loaded` otherwise) |
| `chat` | boolean | `false` | `true` wraps the prompt in the model's ChatML template |
| `system` | string | empty | requires `chat: true` |
| `max_new_tokens` | integer | `64` | 1 … 1,000,000 and bounded by the model context |
| `temperature` | number | `0` | 0 … 10; `0` is exact greedy decoding (the 1.0.0 behaviour) |
| `top_k` | integer | `0` | 0 (disabled) … 1,000,000 |
| `top_p` | number | `1` | (0, 1]; requires `temperature > 0` |
| `seed` | integer | random | any 64-bit signed integer; consumed only when sampling |
| `stop_token_ids` | array of integers | `[eos]` | token ids in the vocabulary |
| `request_id` | string | generated | `[A-Za-z0-9._-]{1,64}` |

Response `200`:

```json
{
  "request_id": "req-14667469097042012691",
  "object": "generation",
  "output": "The capital of France is Paris.",
  "finish_reason": "eos",
  "stop_token": 2,
  "seed_used": -1,
  "prompt_tokens": 21,
  "generated_tokens": 7,
  "timings_ms": {"time_to_first_token": 112.19, "prompt_processing": 112.15,
                 "generation": 834.36, "total": 946.8},
  "throughput": {"prompt_tokens_per_second": 187.25, "generation_tokens_per_second": 7.19}
}
```

`finish_reason` is `eos` (the model emitted its end-of-sequence token or a configured stop token),
`length` (`max_new_tokens` reached) or `cancelled`. `seed_used` is the seed that was actually
consumed, so a sampled run can be replayed exactly; it is `-1` when decoding was greedy, because
greedy decoding consumes no random numbers. `output` is always valid UTF-8 (bytes that cannot form
a character are replaced with U+FFFD, matching the CLI).

### `POST /v1/generate/stream`

Same request body as `/v1/generate`; `stream` is **not** a field — the endpoint you call decides.
Everything is validated before the first byte is streamed, so an invalid request still gets a plain
`4xx` JSON error instead of a half-open stream. Responses are Server-Sent Events
(`Content-Type: text/event-stream`, `Cache-Control: no-cache`); each event carries one JSON object
on a single `data:` line.

```
event: meta
data: {"request_id":"req-7","object":"generation.stream","max_new_tokens":48,"temperature":0.0,"top_k":0,"top_p":1.0}

event: token
data: {"request_id":"req-7","object":"generation.token","delta":"The"}

event: token
data: {"request_id":"req-7","object":"generation.token","delta":" capital"}

event: done
data: {"request_id":"req-7","object":"generation.chunk","output":"The capital …","finish_reason":"eos","…":"same fields as /v1/generate"}
```

Event types: `meta` (exactly once, first), `token` (zero or more), then exactly one terminal event:
`done` (same fields as the non-streaming response, with `"object": "generation.chunk"`) or `error`
(`{"error": {"code", "message", "request_id"}}`). Concatenating the `delta` strings gives a prefix of
`done.output`; `done.output` is byte-identical to what the non-streaming endpoint returns for the
same request (the final UTF-8 flush lands in `output`).

If the client disappears mid-stream (the socket write fails), the server cancels the generation
instead of continuing to compute tokens nobody will read.

### `POST /v1/generate/:request_id/cancel`

Response `200`:

```json
{"object": "generation.cancelled", "request_id": "req-7", "cancelled": true}
```

`404 not_found` when no request with that id is in flight (unknown, already finished, or never
started). Cancellation takes effect at the next token boundary — after the forward pass that is
already running completes — and the request's own response (stream `done` event or body) reports
`finish_reason: "cancelled"`. Cancellation is not an error.

### `GET /v1/metrics`

```json
{
  "requests": {"total": 12, "completed": 9, "cancelled": 1, "rejected": 2, "busy": 1},
  "models": {"loaded": 3, "unloaded": 2},
  "tokens_generated": 143,
  "uptime_ms": 60233.9,
  "peak_memory": {"resident_bytes": 206127104, "source": "windows_psapi"}
}
```

`requests.total` counts generation requests received (`/v1/generate` and
`/v1/generate/stream`); `rejected` counts those refused by validation before any inference ran;
`busy` counts those refused because another request held the generation slot. `peak_memory` is
`null` when the platform cannot report it — the number is never invented. Counters reset on
restart: they describe this process, not a database.

### `GET /v1/capabilities`

Generated from the same constants the handlers enforce, so it cannot drift from the code:

```json
{
  "api_version": "2.0.0",
  "engine_version": "2.0.0",
  "endpoints": {"generate": "POST /v1/generate", "…": "…"},
  "backend": "cpu",
  "gpu": false,
  "streaming": {"transport": "text/event-stream",
                "event_types": {"meta": "meta", "token": "token", "done": "done", "error": "error"}},
  "sampling": {"temperature": {"min": 0.0, "max": 10.0, "default": 0.0},
               "top_k": {"min": 0, "default": 0},
               "top_p": {"min_exclusive": 0.0, "max": 1.0, "default": 1.0},
               "seed": {"optional": true}},
  "limits": {"bind_host": "127.0.0.1", "max_body_bytes": 65536, "keepalive_seconds": 5,
             "max_prompt_bytes": 8388608, "server_context_limit": null, "threads": 0},
  "concurrency": {"model": "single_slot",
                  "note": "one generation request at a time; a second request is refused with 429 busy (batching is Version 7.0.0)"},
  "not_implemented": {"multi_model": "one loaded model (7.0.0)", "batching": "single request at a time (7.0.0)",
                      "authentication": "loopback only (10.0.0)", "gpu": "CPU only (1.0.0)"}
}
```

`limits.server_context_limit` is the `--context` cap, or `null` when the model's own context length
applies. `threads: 0` means "hardware concurrency", the same rule the CLI uses.

## Errors

Every error body has the same shape:

```json
{"error": {"code": "context_length_exceeded",
           "message": "prompt tokens (8180) plus max_new_tokens (64) exceed the model context of 8192 tokens",
           "request_id": "req-7"}}
```

`request_id` is present when the client supplied one (or when the failure happened after the id was
assigned). Status codes are chosen per category:

| Status | Codes | Meaning |
|---|---|---|
| `400` | `invalid_request`, `context_length_exceeded` | malformed body, unknown field, out-of-range value, prompt that does not fit the context |
| `404` | `not_found`, `io_error` | unknown route or request id; model file not found |
| `405` | `invalid_request` | known path, wrong method (`Allow` header lists the methods) |
| `409` | `model_not_loaded` | generating with no model loaded, or a `model` field naming another model |
| `413` | `invalid_request` | request body or prompt over the configured byte limit |
| `422` | `unsupported_architecture`, `unsupported_format`, `unsupported_quantization`, `corrupt_model`, `tokenizer_error`, `model_load_failure` | the file was read but cannot be used |
| `429` | `busy` | another generation request holds the slot (`Retry-After: 1`) |
| `500` | `internal_error` | a bug; the message and the server log carry the detail |
| `507` | `insufficient_memory` | the model does not fit in memory |

`busy` and `model_not_loaded` are new in 2.0.0 (see the changelog). The names are part of the
contract: they are the same `ErrorCode` names the CLI prints as `error[<code>]`, and they are not
renamed without a changelog entry.

## Limits

| Limit | Default | Where it comes from |
|---|---|---|
| Request body | 64 KiB | `--max-body-bytes` (the socket layer additionally refuses bodies over 4× that, so a huge payload is rejected before it is buffered) |
| Prompt | 8 MiB | build-time constant, same as the CLI's `--prompt-file` limit |
| `max_new_tokens` | 1 … 1,000,000 | and bounded by the model context (`context_limit`) |
| `temperature` | 0 … 10 | `sampling::validate` |
| `top_p` | (0, 1] | requires `temperature > 0`, because a nucleus size cannot apply to greedy decoding |
| `request_id` | `[A-Za-z0-9._-]{1,64}` | also the shape of the cancel route |
| Context | model context, optionally capped by `--context` | prompt tokens + `max_new_tokens` must fit |

## Concurrency and cancellation

**One generation request at a time.** The session holds a single generation slot; a second
`/v1/generate` or `/v1/generate/stream` request is refused with `429 busy` rather than queued or
interleaved (batching and fair scheduling are Version 7.0.0). The refusal is immediate: the client
learns it can retry instead of waiting invisibly. `POST /v1/models/load` and `/v1/models/unload`
also return `429 busy` while a generation is running, so a model can never be freed underneath an
active forward pass.

**Cancelling** a request stops it at the next token boundary. The in-flight forward pass completes
first — there is no preemption inside a matrix multiply — then the request's own response reports
`finish_reason: "cancelled"` and the counters record it. A client that stops reading a stream is
cancelled automatically.

**Shutdown** (SIGINT/SIGTERM, i.e. Ctrl+C in the console): the server stops accepting connections,
cancels the in-flight generation so the client gets a terminal `done` event, joins its threads and
the process exits `0`. The CLI's own `serve` loop watches the same flag, so Ctrl+C is a clean
shutdown, not a crash.

## Security

- The API **has no authentication** in 2.0.0, so it binds `127.0.0.1` and refuses any other
  `--host` unless `--allow-remote` is passed explicitly. Binding a non-loopback address exposes
  unauthenticated local inference to the network; do it only behind your own reverse proxy and
  authentication.
- Request bodies, prompt sizes and nesting depth are bounded before parsing; malformed JSON is
  rejected with an offset, never partially applied.
- Nothing in a prompt reaches a shell, filesystem path or log line as a command: prompts are data.
  Logs record model paths, request ids and cancellations — never prompt or completion text.
- Model paths are explicit (a registry id from `--model-dir`, or a path you pass); the server never
  writes to the model directory.

See [`docs/security.md`](security.md) for the wider engine policy.

## Clients

`examples/api_client.py` is a complete, dependency-free example: completions, streaming, model
management, cancellation, metrics. `tests/api/api_integration.py` is the same protocol used as a
test suite, and `tests/api/session_test.cpp` covers the slot and lifecycle semantics in-process.
