# Interface (1.0.0)

1.0.0's stable interface is the **command line plus its JSON output**. There is no HTTP API yet;
`POST /v1/generate`, streaming, cancellation and the model endpoints arrive with Version 2.0.0 and
are listed as *planned* below, not as available routes.

## Commands

```text
kasalix-engine run     --model PATH (--prompt TEXT | --prompt-file PATH)
                       [--chat] [--system TEXT] [--max-new-tokens N]
                       [--context N] [--threads N] [--json] [--quiet|--verbose]
kasalix-engine inspect --model PATH [--json] [--quiet|--verbose]
kasalix-engine version
kasalix-engine help
```

Flags, defaults, ranges and validation are documented in [`configuration.md`](configuration.md).
Exit codes: `0` success, `2` invalid request, `3` model/format failure, `4` context error,
`5` internal error, `130` cancelled.

Errors always go to stderr as `error[<code>]: <message>` — the `<code>` is a stable machine-readable
contract (list in `configuration.md`). Success output goes to stdout: human-readable text, or one
JSON object with `--json`.

## `inspect --json`

```json
{
  "model_file": "SmolLM2-135M-Instruct-Q8_0.gguf",
  "model_name": "Smollm2 135M 8k Lc100K Mix1 Ep2",
  "format": "GGUF v3",
  "architecture": "llama",
  "quantization": "F32+Q8_0",
  "tokenizer": "gpt2",
  "tokenizer_pre": "smollm",
  "tokenizer_unrepresentable_bytes": 21,
  "vocabulary_size": 49152,
  "context_length": 8192,
  "context_limit": 8192,
  "layer_count": 30,
  "hidden_size": 576,
  "head_count": 9,
  "head_count_kv": 3,
  "feed_forward_size": 1536,
  "weight_bytes": 143025408,
  "prompt_format": "chatml",
  "backend": "cpu",
  "device": "host-cpu",
  "threads": 16,
  "load_ms": 60.726,
  "tied_output": true,
  "capabilities": {
    "text_input": true, "text_output": true, "chat": true,
    "image_input": false, "audio_input": false, "audio_output": false,
    "tool_calling": false, "gpu": false
  }
}
```

Every value is derived from the file that was actually read. `backend` is always `cpu` in 1.0.0 and
`gpu` is `false`; the engine never reports a backend it did not use.

## `run --json`

```json
{
  "model_file": "SmolLM2-135M-Instruct-Q8_0.gguf",
  "model_name": "Smollm2 135M 8k Lc100K Mix1 Ep2",
  "architecture": "llama",
  "quantization": "F32+Q8_0",
  "backend": "cpu",
  "device": "host-cpu",
  "threads": 4,
  "prompt_format": "chatml",
  "output": "A CPU (Central Processing Unit) is a hardware component ...",
  "finish_reason": "length",
  "stop_token": -1,
  "prompt_tokens": 14,
  "generated_tokens": 24,
  "timings_ms": {
    "model_load": 57.04, "time_to_first_token": 138.16,
    "prompt_processing": 138.13, "generation": 5647.55, "total": 5786.33
  },
  "throughput": { "prompt_tokens_per_second": 101.36, "generation_tokens_per_second": 4.07 },
  "peak_memory": { "resident_bytes": 205496320, "source": "windows_psapi" }
}
```

- `finish_reason`: `length` | `eos` | `stop_token`.
- `stop_token`: the token id that ended generation, or `-1`.
- `timings_ms.model_load` is part of the total: `run` is one process per request.
- `peak_memory` may be `null` when the platform provides no measurement (then `source` is absent).
- Without `--json`, generated text is written incrementally to stdout (token-by-token), so a caller
  can pipe it.

## Planned (Version 2.0.0, not implemented)

| Route | Status |
|---|---|
| `GET /health` | planned |
| `GET /v1/status` | planned |
| `GET /v1/models` | planned |
| `POST /v1/models/load`, `/unload` | planned |
| `POST /v1/generate` | planned |
| `POST /v1/generate/stream` (SSE) | planned |
| `POST /v1/generate/{request_id}/cancel` | planned |
| `GET /v1/metrics`, `GET /v1/capabilities` | planned |

A Python server should shell out to `kasalix-engine ... --json` (or read the JSON on stdout) for now;
that is already a stable, documented contract. Nothing in `src/` is exposed as a library API yet, so
integration never has to touch engine internals.
