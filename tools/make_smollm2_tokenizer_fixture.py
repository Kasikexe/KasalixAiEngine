#!/usr/bin/env python3
"""Build the offline SmolLM2 tokenizer fixture used by the C++ tests.

The fixture contains only tokenizer metadata (vocabulary pieces, merge order and
special-token IDs) from the Apache-2.0 SmolLM2-135M-Instruct tokenizer, plus
known-answer encodings produced by the Hugging Face `tokenizers` reference
implementation. No model weights are included.

Usage:
  python tools/make_smollm2_tokenizer_fixture.py path/to/tokenizer.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tests" / "fixtures" / "smollm2"

CASES = [
    "",
    "hello",
    "hello world",
    "Hello, world!",
    "  two  spaces",
    "it's fine",
    "don't stop",
    "I'll've",
    "line\nbreak",
    "Hello\nWorld",
    "na\u00efve caf\u00e9",
    "the world",
    "1234",
    " 12",
    "12 34",
    "3.14159",
    "1,2,3",
    "a\tb",
    "UPPERCASE lower",
    "\n\n\n",
    "trailing space ",
    "  ",
    "a-b_c",
    "{\"a\": 1}",
    "http://x.y/z?q=1",
    "emoji \U0001f600 test",
    "\u65e5\u672c\u8a9e",
    "\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440",
    "This is a longer sentence, with punctuation; and a newline.\nSecond line.",
    "x" * 64,
]


def main() -> None:
    tokenizer_path = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/smollm2_tokenizer.json")
    document = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    reference = Tokenizer.from_file(str(tokenizer_path))
    vocab = reference.get_vocab()
    if len(vocab) != 49152:
        raise SystemExit(f"unexpected vocabulary size {len(vocab)}")

    special_ids = {entry["id"] for entry in document.get("added_tokens", []) if entry["special"]}
    merges = document["model"]["merges"]

    OUTPUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# SmolLM2-135M-Instruct tokenizer metadata (Apache-2.0, HuggingFaceTB).",
        "# Format: V <id> <token_type> <hex(piece)> | M <hex(merge)> | BOS/EOS/ADD_BOS",
        "PRE smollm",
        "BOS 1",
        "EOS 2",
        "ADD_BOS 0",
    ]
    pieces: list[str | None] = [None] * len(vocab)
    for piece, index in vocab.items():
        pieces[index] = piece
    if any(piece is None for piece in pieces):
        raise SystemExit("vocabulary ids are not contiguous")
    for token_id, piece in enumerate(pieces):
        token_type = 3 if token_id in special_ids else 1
        assert piece is not None
        lines.append(f"V {token_id} {token_type} {piece.encode('utf-8').hex()}")
    for merge in merges:
        text = merge if isinstance(merge, str) else " ".join(merge)
        lines.append(f"M {text.encode('utf-8').hex()}")

    (OUTPUT / "tokenizer_fixture.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )

    case_lines = ["# hex(text) ids"]
    for text in CASES:
        encoded = reference.encode(text, add_special_tokens=False)
        case_lines.append(f"{text.encode('utf-8').hex()} {', '.join(map(str, encoded.ids))}")
    (OUTPUT / "tokenizer_cases.txt").write_text(
        "\n".join(case_lines) + "\n", encoding="utf-8", newline="\n"
    )

    # ChatML prompt ids: <hex(system)> <hex(user)> <ids>. Guards the prompt builder
    # against drift from the reference tokenizer.
    chat_cases = [
        ("", "Say hello in three words."),
        ("Answer briefly.", "What is the capital of France?"),
        ("", ""),
        ("You are terse.", "Name three colors."),
    ]
    chat_lines = ["# hex(system) hex(user) ids"]
    for system, user in chat_cases:
        ids: list[int] = []
        if system:
            ids += [1] + reference.encode(f"system\n{system}", add_special_tokens=False).ids
            ids += [2] + reference.encode("\n", add_special_tokens=False).ids
        ids += [1] + reference.encode(f"user\n{user}", add_special_tokens=False).ids
        ids += [2] + reference.encode("\n", add_special_tokens=False).ids
        ids += [1] + reference.encode("assistant\n", add_special_tokens=False).ids
        chat_lines.append(
            f"{system.encode('utf-8').hex()} {user.encode('utf-8').hex()} "
            f"{', '.join(map(str, ids))}"
        )
    (OUTPUT / "chat_prompt_cases.txt").write_text(
        "\n".join(chat_lines) + "\n", encoding="utf-8", newline="\n"
    )

    print(f"wrote {len(vocab)} tokens and {len(merges)} merges to {OUTPUT}")


if __name__ == "__main__":
    main()
