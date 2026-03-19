from __future__ import annotations

import argparse
from pathlib import Path

from chimera.data.tokenizer import compute_token_bytes, train_tokenizer_from_texts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a RustBPE tokenizer for Chimera.")
    parser.add_argument("inputs", nargs="+", help="Plain-text input files.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to save tokenizer artifacts.",
    )
    parser.add_argument("--vocab-size", type=int, default=16_000, help="Tokenizer vocabulary size.")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=50_000_000,
        help="Maximum characters to read.",
    )
    parser.add_argument(
        "--doc-cap",
        type=int,
        default=10_000,
        help="Maximum characters per document.",
    )
    return parser


def iter_texts(paths: list[str], max_chars: int, doc_cap: int):
    seen = 0
    for path in paths:
        text = Path(path).read_text()
        for line in text.splitlines():
            doc = line[:doc_cap]
            if not doc:
                continue
            seen += len(doc)
            yield doc
            if seen >= max_chars:
                return


def main() -> None:
    args = build_parser().parse_args()
    tokenizer = train_tokenizer_from_texts(
        iter_texts(args.inputs, max_chars=args.max_chars, doc_cap=args.doc_cap),
        vocab_size=args.vocab_size,
    )
    tokenizer.save(args.output_dir)
    token_bytes = compute_token_bytes(tokenizer)
    output = Path(args.output_dir)
    (output / "token_bytes.txt").write_text("\n".join(str(x) for x in token_bytes))
    print(f"saved tokenizer to {output}")
    print(f"vocab_size={tokenizer.get_vocab_size()}")
