# Configuration (1.0.0)

Every setting listed here exists, has a documented default and an observable effect. Settings that
belong to later milestones are listed separately as **not implemented**, and requesting them fails
rather than being ignored.

```bash
kasalix-engine run --model PATH (--prompt TEXT | --prompt-file PATH)
                   [--chat] [--system TEXT] [--max-new-tokens N]
                   [--context N] [--threads N] [--json] [--quiet|--verbose]
kasalix-engine inspect --model PATH [--json] [--quiet|--verbose]
kasalix-engine version
kasalix-engine help
```

## Implemented

| Setting | Type | Default | Validation | Effect |
|---|---|---|---|---|
| `--model PATH` | path | required | must exist, be readable, have GGUF magic, supported architecture/dtypes | model to load |
| `--prompt TEXT` | string | one of prompt/prompt-file required | non-empty after tokenization | raw or chat user prompt |
| `--prompt-file PATH` | path | – | `-` = stdin, max 8 MiB | prompt read from a file |
| `--chat` | flag | off | requires ChatML control tokens in the tokenizer | wraps the prompt as `<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n` |
| `--system TEXT` | string | empty | requires `--chat`; no newlines in the role | adds a `system` message before the user message |
| `--max-new-tokens N` | int | 64 | 1 … 1,000,000; values beyond the context fail with `context_length_exceeded` | maximum tokens generated |
| `--context N` | int | model context (8192) | 1 … model context | caps the usable context; prompts beyond it fail with `context_length_exceeded` |
| `--threads N` | int | hardware concurrency | 1 … 1024 | worker threads for the CPU backend |
| `--json` | flag | off | – | prints one JSON object instead of human text |
| `--quiet` / `--verbose` | flag | normal / off | mutually exclusive | log level: warnings only / debug |

Model-side settings are read from the GGUF file, not from flags: context length, head counts, RoPE
theta, RMSNorm epsilon, tied embeddings, tokenizer metadata. `inspect --json` prints exactly what was
detected, including `prompt_format`, `quantization`, `context_limit` and `capabilities`.

## Reported (no flag, output only)

- `timings_ms`: `model_load`, `time_to_first_token`, `prompt_processing`, `generation`, `total`.
- `throughput`: `prompt_tokens_per_second`, `generation_tokens_per_second`.
- `peak_memory`: `resident_bytes` plus the measurement `source` (`windows_psapi` on Windows,
  `proc_status` on Linux, `unavailable` when the platform provides neither).
- `finish_reason`: `length`, `eos`, `stop_token`; `stop_token` is `-1` when unused.
- `prompt_tokens`, `generated_tokens`, `prompt_format`, `backend`, `device`, `threads`.

## Not implemented in 1.0.0 (rejected, not ignored)

| Setting | Status | Planned |
|---|---|---|
| `--temperature`, `--top-k`, `--top-p`, `--seed` | rejected with `invalid_request` (greedy only) | 2.0.0 |
| `--gpu`, device selection, layer offload | rejected; only `cpu` exists | 6.0.0 |
| `--n-cpu-moe`, expert offload | rejected (no MoE support) | 8.0.0 |
| HTTP bind address / port, idle timeout | rejected (no service) | 2.0.0 |
| Config file (TOML/JSON), presets, profiles | rejected (no file support) | 3.0.0 |
| KV-cache size / type, batching, scheduler limits | rejected (no cache/batching) | 5.0.0 / 7.0.0 |

There is intentionally no `examples/config.example.toml` yet: shipping a configuration file for an
unimplemented loader would imply support that does not exist. Once 3.0.0 lands, the schema is
documented here with defaults, ranges and migration notes, and the example file appears then.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 2 | invalid request / rejected setting (`invalid_request`) |
| 3 | model or format failure (`unsupported_*`, `corrupt_model`, `model_load_failure`, `io_error`) |
| 4 | context error (`context_length_exceeded`) |
| 5 | internal error (`internal_error`, `insufficient_memory`, `backend_unavailable`) |
| 130 | cancelled (SIGINT / Ctrl+C) |

Errors always print as `error[<code>]: message` on stderr, including with `--json` (the JSON object
on stdout is written only for successful runs). The code names are a stable contract and are what
scripts should match on.
