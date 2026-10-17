# Supported models (1.0.0)

1.0.0 supports exactly one model family, one format subset and three tensor types. Everything else is
rejected with a specific error code. Recognizing a file is not the same as being able to run it.

## Supported architecture: `llama`

A decoder-only transformer with:

- RMSNorm before attention and before the feed-forward block;
- grouped-query attention (query heads divisible by KV heads);
- rotary position embeddings in llama.cpp's "norm" layout (adjacent dimension pairs, rotation of
  `(2i, 2i+1)` by `theta^(-2i/head_dim)`), with `llama.rope.freq_base` respected;
- SwiGLU feed-forward (`silu(gate) * up`);
- optional tied output embedding (`llama.tie_word_embeddings` / absence of `output.weight`);
- token embedding of type F32/F16/Q8_0; all matrix weights F32/F16/Q8_0.

Rejected, with the error code shown:

| Condition | Error code |
|---|---|
| `general.architecture` is not `llama` | `unsupported_architecture` |
| GGUF magic/version is not v2/v3 | `unsupported_format` |
| missing, duplicated or impossible metadata | `corrupt_model` |
| tensor type other than F32/F16/Q8_0 | `unsupported_quantization` |
| missing/mismatched tensor shape for the architecture | `model_load_failure` |
| trailing data, truncated tensor data, out-of-range offsets | `corrupt_model` |

## Supported tokenizer

`tokenizer.ggml.model = gpt2`: byte-level BPE with merges, special-token ids and
`tokenizer.ggml.pre` respected. The SmolLM2/GPT-2 pre-tokenizer split is implemented for the
`smollm`/`llama-bpe`-style vocabularies. Unicode letter/number classification is exact for ASCII and
approximate elsewhere, so pathological non-ASCII prompts may split differently from the reference
implementation; round-trip and reference-fixture tests cover the common cases.

## Supported model: SmolLM2-135M-Instruct (Q8_0)

| Field | Value |
|---|---|
| Engine model id | `smollm2-135m-instruct-q8_0` |
| Architecture | `llama` |
| Format | GGUF v3 |
| Quantization | F32 (norms) + Q8_0 (matrices) — reported as `F32+Q8_0` |
| Tokenizer | `gpt2` byte-level BPE, pre-tokenizer `smollm` |
| Context length | 8192 (engine cap: `llama.context_length`) |
| Vocabulary | 49152 |
| Layers / hidden | 30 / 576 |
| Heads (query/KV) | 9 / 3, head dim 64 |
| Feed-forward | 1536 |
| RoPE theta | 100000 |
| RMSNorm epsilon | 1e-5 |
| Tied output embedding | yes |
| Prompt format | ChatML (`<|im_start|>role\ncontent<|im_end|>\n`, plus `<|im_start|>assistant\n`) |
| License | Apache-2.0 (model and tokenizer) |
| Source | `https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF` → `SmolLM2-135M-Instruct-Q8_0.gguf` |
| File size | 144,811,360 bytes |
| SHA-256 | `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` |
| Upstream | `HuggingFaceTB/SmolLM2-135M-Instruct`, Apache-2.0 |

Weights are **not** committed to this repository; download instructions and the expected hash are in
the [README](../README.md). The machine-readable capability manifest is
[`supported-models.json`](supported-models.json).

### Measured footprint (this development machine)

- Weights resident: 143,025,408 bytes (136 MiB).
- Peak process working set during a chat request: ~196 MB.
- Model load from page cache: ~65 ms.

## Adding another model

Do not add a name to a list; add support:

1. Confirm the architecture's tensor naming and layout from public documentation, and record the
   exact file, size, hash and license.
2. Extend `src/model/config.cpp` validation for the new metadata, or reject it explicitly.
3. Implement the architecture's forward pass behind the existing `ForwardPass` interface.
4. Add a synthetic fixture with independently computed reference logits
   (`tools/make_tiny_fixture.py` shows the pattern), then a real-model smoke test.
5. Update this document, `supported-models.json`, and `CHANGELOG.md`.
