#!/usr/bin/env python3
"""Generate the synthetic GGUF fixtures used by the engine tests.

Everything here is synthetic test data created by this project (no model weights
from a third party). The generator writes:

  tests/fixtures/tiny-llama/tiny-llama.gguf      valid tiny Llama model
  tests/fixtures/tiny-llama/expected-logits.txt  NumPy reference logits
  tests/fixtures/tiny-llama/tokenizer_cases.txt  known-answer BPE cases
  tests/fixtures/tiny-llama/unsupported-arch.gguf
  tests/fixtures/tiny-llama/unsupported-quant.gguf
  tests/fixtures/tiny-llama/truncated.gguf
  tests/fixtures/tiny-llama/truncated-tensor.gguf
  tests/fixtures/tiny-llama/bad-magic.gguf
  tests/fixtures/tiny-llama/bad-dims.gguf

The NumPy code in this file is a *reference implementation for testing only*; the
engine never calls it. It mirrors the documented Llama forward pass so that the C++
implementation can be checked numerically.

Usage:
  python tools/make_tiny_fixture.py
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "tiny-llama"

HIDDEN = 32
LAYERS = 2
HEADS = 4
KV_HEADS = 2
HEAD_DIM = HIDDEN // HEADS
FFN = 64
VOCAB_BYTES = 256
CONTEXT = 128
RMS_EPS = 1e-5
ROPE_THETA = 10000.0

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
ALIGNMENT = 32

GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q4_K = 12

# GGUF metadata value types
T_UINT32 = 4
T_INT32 = 5
T_FLOAT32 = 6
T_BOOL = 7
T_STRING = 8
T_ARRAY = 9


def gpt2_byte_pieces() -> list[str]:
    """GPT-2 bytes-to-unicode mapping, byte -> UTF-8 encoded piece."""
    printable = set(range(ord("!"), ord("~") + 1))
    printable |= set(range(ord("¡"), ord("¬") + 1))
    printable |= set(range(ord("®"), ord("ÿ") + 1))
    mapping = {}
    next_code_point = 256
    for byte in range(256):
        if byte in printable:
            mapping[byte] = chr(byte)
        else:
            mapping[byte] = chr(next_code_point)
            next_code_point += 1
    return [mapping[byte] for byte in range(256)]


BYTE_PIECES = gpt2_byte_pieces()
BYTE_TO_PIECE = {bytes([b]).decode("latin1"): BYTE_PIECES[b] for b in range(256)}


def build_vocab() -> tuple[list[str], list[int], list[str]]:
    tokens = list(BYTE_PIECES)
    token_types = [1] * len(tokens)

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    for text in specials:
        tokens.append(text)
        token_types.append(3)

    # Merges are pairs of existing pieces. They exercise multi-byte BPE.
    merge_pairs = [
        ("h", "e"),
        ("l", "l"),
        ("he", "ll"),
        ("hell", "o"),
        ("\u0120", "t"),
        ("\u0120t", "h"),
        ("\u0120th", "e"),
        ("\u0120", "w"),
        ("w", "o"),
        ("wo", "r"),
        ("wor", "l"),
        ("worl", "d"),
        ("\u0120", "c"),
        ("c", "a"),
        ("ca", "t"),
    ]
    merges = [f"{left} {right}" for left, right in merge_pairs]
    for left, right in merge_pairs:
        tokens.append(left + right)
        token_types.append(1)
    return tokens, token_types, merges


TOKENS, TOKEN_TYPES, MERGES = build_vocab()
VOCAB = len(TOKENS)
TOKEN_LOOKUP = {token: index for index, token in enumerate(TOKENS)}


# ---------------------------------------------------------------------------
# GGUF writing
# ---------------------------------------------------------------------------


def gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def gguf_value(value) -> bytes:
    if isinstance(value, str):
        return struct.pack("<I", T_STRING) + gguf_string(value)
    if isinstance(value, bool):
        return struct.pack("<I", T_BOOL) + struct.pack("<B", 1 if value else 0)
    if isinstance(value, float):
        return struct.pack("<I", T_FLOAT32) + struct.pack("<f", value)
    if isinstance(value, int):
        return struct.pack("<I", T_INT32) + struct.pack("<i", value)
    if isinstance(value, list):
        if not value:
            raise ValueError("empty arrays need an explicit element type")
        if isinstance(value[0], str):
            header = struct.pack("<I", T_ARRAY) + struct.pack("<I", T_STRING)
            return header + struct.pack("<Q", len(value)) + b"".join(
                gguf_string(item) for item in value
            )
        if isinstance(value[0], int):
            header = struct.pack("<I", T_ARRAY) + struct.pack("<I", T_INT32)
            return header + struct.pack("<Q", len(value)) + b"".join(
                struct.pack("<i", item) for item in value
            )
    raise TypeError(f"unsupported metadata value {value!r}")


def quantize_q8_0(matrix: np.ndarray) -> bytes:
    """GGML Q8_0: blocks of 32 with an fp16 scale followed by 32 int8 values."""
    assert matrix.ndim == 2
    rows, cols = matrix.shape
    assert cols % 32 == 0
    flat = matrix.astype(np.float32).reshape(rows, cols // 32, 32)
    out = bytearray()
    for block in flat.reshape(-1, 32):
        scale = float(np.max(np.abs(block))) / 127.0
        if scale == 0.0:
            scale = 1.0
        half = np.float16(scale).astype(np.float16)
        quants = np.clip(np.rint(block / float(half)), -127, 127).astype(np.int8)
        out += struct.pack("<e", float(half))
        out += quants.tobytes()
    return bytes(out)


def dequantize_q8_0(data: bytes, rows: int, cols: int) -> np.ndarray:
    blocks = rows * cols // 32
    values = np.zeros(rows * cols, dtype=np.float32)
    offset = 0
    for block in range(blocks):
        scale = struct.unpack_from("<e", data, offset)[0]
        offset += 2
        quants = np.frombuffer(data[offset : offset + 32], dtype=np.int8).astype(np.float32)
        offset += 32
        values[block * 32 : (block + 1) * 32] = quants * np.float32(scale)
    return values.reshape(rows, cols)


def build_weights(seed: int = 20261017) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def normal(shape):
        return (rng.standard_normal(shape) * 0.08).astype(np.float32)

    weights = {
        "token_embd.weight": normal((VOCAB, HIDDEN)),
        "output_norm.weight": np.ones(HIDDEN, dtype=np.float32),
    }
    for layer in range(LAYERS):
        prefix = f"blk.{layer}."
        weights[prefix + "attn_norm.weight"] = np.ones(HIDDEN, dtype=np.float32)
        weights[prefix + "attn_q.weight"] = normal((HIDDEN, HIDDEN))
        weights[prefix + "attn_k.weight"] = normal((KV_HEADS * HEAD_DIM, HIDDEN))
        weights[prefix + "attn_v.weight"] = normal((KV_HEADS * HEAD_DIM, HIDDEN))
        weights[prefix + "attn_output.weight"] = normal((HIDDEN, HIDDEN))
        weights[prefix + "ffn_norm.weight"] = np.ones(HIDDEN, dtype=np.float32)
        weights[prefix + "ffn_gate.weight"] = normal((FFN, HIDDEN))
        weights[prefix + "ffn_up.weight"] = normal((FFN, HIDDEN))
        weights[prefix + "ffn_down.weight"] = normal((HIDDEN, FFN))
    return weights


def metadata(architecture: str = "llama") -> list[tuple[str, bytes]]:
    return [
        ("general.architecture", gguf_value(architecture)),
        ("general.name", gguf_value("kasalix-tiny-llama-fixture")),
        ("general.alignment", gguf_value(ALIGNMENT)),
        ("llama.context_length", gguf_value(CONTEXT)),
        ("llama.embedding_length", gguf_value(HIDDEN)),
        ("llama.block_count", gguf_value(LAYERS)),
        ("llama.feed_forward_length", gguf_value(FFN)),
        ("llama.attention.head_count", gguf_value(HEADS)),
        ("llama.attention.head_count_kv", gguf_value(KV_HEADS)),
        ("llama.attention.layer_norm_rms_epsilon", gguf_value(RMS_EPS)),
        ("llama.rope.freq_base", gguf_value(ROPE_THETA)),
        ("tokenizer.ggml.model", gguf_value("gpt2")),
        ("tokenizer.ggml.tokens", gguf_value(TOKENS)),
        ("tokenizer.ggml.token_type", gguf_value(TOKEN_TYPES)),
        ("tokenizer.ggml.merges", gguf_value(MERGES)),
        ("tokenizer.ggml.bos_token_id", gguf_value(TOKEN_LOOKUP["<|im_start|>"])),
        ("tokenizer.ggml.eos_token_id", gguf_value(TOKEN_LOOKUP["<|im_end|>"])),
        ("tokenizer.ggml.add_bos_token", gguf_value(False)),
        (
            "tokenizer.chat_template",
            gguf_value(
                "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}"
                "<|im_end|>\n{% endfor %}<|im_start|>assistant\n"
            ),
        ),
    ]


def write_gguf(
    path: Path,
    *,
    architecture: str = "llama",
    force_q4k_tensor: str | None = None,
    truncate_data: bool = False,
) -> None:
    weights = build_weights()
    entries = metadata(architecture)

    header = struct.pack("<I", GGUF_MAGIC) + struct.pack("<I", GGUF_VERSION)
    header += struct.pack("<Q", len(weights)) + struct.pack("<Q", len(entries))

    meta_bytes = b""
    for key, encoded in entries:
        meta_bytes += gguf_string(key) + encoded

    payloads: list[tuple[str, bytes]] = []
    for name, matrix in weights.items():
        data = quantize_q8_0(matrix) if name == "token_embd.weight" else matrix.astype("<f4").tobytes()
        payloads.append((name, data))

    # Tensor info offsets are relative to the aligned data section, so they can only
    # be written after the header/metadata/tensor-info sizes are known. Rebuild with
    # offsets now.
    def build(offsets: dict[str, int]) -> bytes:
        infos = b""
        for name, matrix in weights.items():
            if matrix.ndim == 1:
                dims = [matrix.shape[0]]
            else:
                dims = [matrix.shape[1], matrix.shape[0]]
            type_id = GGML_F32
            if name == "token_embd.weight":
                type_id = GGML_Q8_0
            if name == force_q4k_tensor:
                type_id = GGML_Q4_K
            infos += gguf_string(name)
            infos += struct.pack("<I", len(dims))
            infos += b"".join(struct.pack("<Q", dim) for dim in dims)
            infos += struct.pack("<I", type_id)
            infos += struct.pack("<Q", offsets[name])
        return infos

    zero_offsets = {name: 0 for name, _ in payloads}
    body = header + meta_bytes + build(zero_offsets)
    data_start = len(body)
    aligned_start = (data_start + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT

    offsets: dict[str, int] = {}
    data = bytearray()
    for name, payload in payloads:
        offsets[name] = len(data)
        data += payload
        while len(data) % ALIGNMENT:
            data.append(0)

    body = header + meta_bytes + build(offsets)
    assert len(body) == data_start
    output = body + b"\0" * (aligned_start - data_start) + bytes(data)
    if truncate_data:
        output = output[: aligned_start + max(1, len(data) // 2)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(output)


# ---------------------------------------------------------------------------
# NumPy reference forward pass (testing only)
# ---------------------------------------------------------------------------


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    scale = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32) + eps)
    return (x * scale * weight).astype(np.float32)


def rope(values: np.ndarray, positions: np.ndarray, heads: int, head_dim: int) -> np.ndarray:
    # llama.cpp "norm" layout: dimension (2i, 2i+1) is one rotated pair. GGUF
    # Llama conversions permute Q/K rows into this layout, so the engine must
    # rotate adjacent dimensions rather than Hugging Face's half-split pairs.
    seq = values.shape[0]
    out = values.reshape(seq, heads, head_dim).copy()
    half = head_dim // 2
    for t in range(seq):
        pos = float(positions[t])
        for i in range(half):
            freq = pos / (ROPE_THETA ** (2.0 * i / head_dim))
            cos = np.float32(np.cos(freq))
            sin = np.float32(np.sin(freq))
            for head in range(heads):
                x0 = out[t, head, 2 * i]
                x1 = out[t, head, 2 * i + 1]
                out[t, head, 2 * i] = np.float32(x0 * cos - x1 * sin)
                out[t, head, 2 * i + 1] = np.float32(x0 * sin + x1 * cos)
    return out.reshape(seq, heads * head_dim)


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exps = np.exp(shifted).astype(np.float32)
    return (exps / np.sum(exps, dtype=np.float32)).astype(np.float32)


def forward(tokens: list[int]) -> np.ndarray:
    weights = build_weights()
    embedding_raw = quantize_q8_0(weights["token_embd.weight"])
    embedding = dequantize_q8_0(embedding_raw, VOCAB, HIDDEN)

    seq = len(tokens)
    state = embedding[np.array(tokens, dtype=np.int64)].astype(np.float32)
    positions = np.arange(seq, dtype=np.float32)

    for layer in range(LAYERS):
        prefix = f"blk.{layer}."
        normed = rms_norm(state, weights[prefix + "attn_norm.weight"], RMS_EPS)
        q = (normed @ weights[prefix + "attn_q.weight"].T).astype(np.float32)
        k = (normed @ weights[prefix + "attn_k.weight"].T).astype(np.float32)
        v = (normed @ weights[prefix + "attn_v.weight"].T).astype(np.float32)
        q = rope(q, positions, HEADS, HEAD_DIM)
        k = rope(k, positions, KV_HEADS, HEAD_DIM)
        q = q.reshape(seq, HEADS, HEAD_DIM)
        k = k.reshape(seq, KV_HEADS, HEAD_DIM)
        v = v.reshape(seq, KV_HEADS, HEAD_DIM)

        attention = np.zeros((seq, HEADS, HEAD_DIM), dtype=np.float32)
        group = HEADS // KV_HEADS
        for t in range(seq):
            for head in range(HEADS):
                kv_head = head // group
                scores = np.array(
                    [
                        np.float32(np.dot(q[t, head], k[s, kv_head]))
                        / np.float32(math.sqrt(HEAD_DIM))
                        for s in range(t + 1)
                    ],
                    dtype=np.float32,
                )
                probs = softmax(scores)
                attention[t, head] = np.sum(
                    probs[:, None] * v[: t + 1, kv_head], axis=0, dtype=np.float32
                )
        projected = (attention.reshape(seq, HIDDEN) @ weights[prefix + "attn_output.weight"].T).astype(
            np.float32
        )
        state = state + projected

        normed = rms_norm(state, weights[prefix + "ffn_norm.weight"], RMS_EPS)
        gate = (normed @ weights[prefix + "ffn_gate.weight"].T).astype(np.float32)
        up = (normed @ weights[prefix + "ffn_up.weight"].T).astype(np.float32)
        gate = (gate / (1.0 + np.exp(-gate))).astype(np.float32) * up
        down = (gate @ weights[prefix + "ffn_down.weight"].T).astype(np.float32)
        state = state + down

    final = rms_norm(state[-1], weights["output_norm.weight"], RMS_EPS)
    return (final @ embedding.T).astype(np.float32)


# ---------------------------------------------------------------------------
# Tokenizer reference (testing only)
# ---------------------------------------------------------------------------


def is_space(ch: str) -> bool:
    return ch.isspace()


def is_letter(ch: str) -> bool:
    return ch.isalpha()


def is_number(ch: str) -> bool:
    return ch.isdigit()


def pretokenize(text: str) -> list[str]:
    segments: list[str] = []
    i = 0
    lower = text.lower()
    while i < len(text):
        ch = text[i]
        matched_contraction = False
        if ch == "'":
            for suffix in ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d"):
                if lower.startswith(suffix, i):
                    segments.append(text[i : i + len(suffix)])
                    i += len(suffix)
                    matched_contraction = True
                    break
            if matched_contraction:
                continue

        start = i
        if ch == " " and i + 1 < len(text):
            nxt = text[i + 1]
            if is_letter(nxt) or is_number(nxt) or not (nxt.isspace()):
                start = i + 1

        if is_letter(text[start]):
            end = start
            while end < len(text) and is_letter(text[end]):
                end += 1
            segments.append(text[i:end])
            i = end
            continue
        if is_number(text[start]):
            end = start
            while end < len(text) and is_number(text[end]):
                end += 1
            segments.append(text[i:end])
            i = end
            continue
        if not text[start].isspace():
            end = start
            while end < len(text) and not text[end].isspace():
                end += 1
            segments.append(text[i:end])
            i = end
            continue
        if is_space(ch):
            end = i
            while end < len(text) and text[end].isspace():
                end += 1
            emit_end = end if end == len(text) else (end - 1 if end > i + 1 else end)
            if emit_end > i:
                segments.append(text[i:emit_end])
            i = emit_end
            continue
        segments.append(text[i])
        i += 1
    return segments


def reference_encode(text: str) -> list[int]:
    merge_rank = {merge: rank for rank, merge in enumerate(MERGES)}
    ids: list[int] = []
    for segment in pretokenize(text):
        symbols = [BYTE_TO_PIECE[chr(byte)] for byte in segment.encode("utf-8")]
        while len(symbols) > 1:
            best_rank = None
            best_index = 0
            for index in range(len(symbols) - 1):
                rank = merge_rank.get(symbols[index] + " " + symbols[index + 1])
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_index = index
            if best_rank is None:
                break
            left, right = symbols[best_index], symbols[best_index + 1]
            merged = []
            index = 0
            while index < len(symbols):
                if index + 1 < len(symbols) and symbols[index] == left and symbols[index + 1] == right:
                    merged.append(left + right)
                    index += 2
                else:
                    merged.append(symbols[index])
                    index += 1
            symbols = merged
        ids.extend(TOKEN_LOOKUP[symbol] for symbol in symbols)
    return ids


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)

    write_gguf(FIXTURES / "tiny-llama.gguf")
    write_gguf(FIXTURES / "unsupported-arch.gguf", architecture="qwen2")
    write_gguf(FIXTURES / "unsupported-quant.gguf", force_q4k_tensor="blk.0.attn_q.weight")
    write_gguf(FIXTURES / "truncated-tensor.gguf", truncate_data=True)

    valid = (FIXTURES / "tiny-llama.gguf").read_bytes()
    (FIXTURES / "truncated.gguf").write_bytes(valid[: len(valid) // 3])
    (FIXTURES / "bad-magic.gguf").write_bytes(b"XXXX" + valid[4:])

    # A minimal file with an impossible tensor dimension.
    bad_dims = struct.pack("<I", GGUF_MAGIC) + struct.pack("<I", GGUF_VERSION)
    bad_dims += struct.pack("<Q", 1) + struct.pack("<Q", 0)
    bad_dims += gguf_string("bad") + struct.pack("<I", 1)
    bad_dims += struct.pack("<Q", 0xFFFFFFFFFFFFFFFF)
    bad_dims += struct.pack("<I", GGML_F32) + struct.pack("<Q", 0)
    bad_dims += b"\0" * 64
    (FIXTURES / "bad-dims.gguf").write_bytes(bad_dims)

    prompt_tokens = reference_encode("hello world")
    logits = forward(prompt_tokens)
    lines = ["TOKENS " + " ".join(str(token) for token in prompt_tokens)]
    lines.append(f"LOGITS {len(logits)}")
    lines.extend(f"{value:.9g}" for value in logits)
    (FIXTURES / "expected-logits.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )

    cases = [
        "",
        "hello",
        "hello world",
        "Hello, world!",
        "  two  spaces",
        "it's fine",
        "line\nbreak",
        "na\u00efve caf\u00e9",
        "the world",
        "a\tb",
        "don't stop",
        "1234",
        "<|im_start|>",
    ]
    case_lines = ["# hex(text) ids"]
    for text in cases:
        ids = ", ".join(str(token) for token in reference_encode(text))
        case_lines.append(f"{text.encode('utf-8').hex()} {ids}")
    (FIXTURES / "tokenizer_cases.txt").write_text(
        "\n".join(case_lines) + "\n", encoding="utf-8", newline="\n"
    )

    print(f"wrote fixtures to {FIXTURES}")
    print(f"vocab={VOCAB} layers={LAYERS} prompt_tokens={prompt_tokens}")


if __name__ == "__main__":
    main()
