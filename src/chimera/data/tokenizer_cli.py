from __future__ import annotations

import argparse
from pathlib import Path

from chimera.data.tokenizer import (
    LOCAL_TEXT_TOKENIZER_ROOT,
    RustBPETokenizer,
    ensure_tokenizer_for_vocab,
    save_tokenizer_artifacts,
    tokenizer_dir_for_vocab,
    train_tokenizer_from_texts,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a RustBPE tokenizer for Chimera.")
    parser.add_argument("inputs", nargs="+", help="Plain-text input files.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Explicit directory for tokenizer artifacts. Defaults to the cache-by-vocab path.",
    )
    parser.add_argument(
        "--cache-root",
        default=str(LOCAL_TEXT_TOKENIZER_ROOT),
        help="Root directory for cached tokenizers keyed by vocab size.",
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
    if args.output_dir is None:
        artifact = ensure_tokenizer_for_vocab(
            iter_texts(args.inputs, max_chars=args.max_chars, doc_cap=args.doc_cap),
            vocab_size=args.vocab_size,
            root_dir=args.cache_root,
        )
        output = artifact.directory
        tokenizer = artifact.tokenizer
        action = "trained" if artifact.created else "loaded"
    else:
        output = Path(args.output_dir)
        pickle_path = output / "tokenizer.pkl"
        if pickle_path.exists():
            tokenizer = RustBPETokenizer.from_directory(str(output))
            action = "loaded"
        else:
            tokenizer = train_tokenizer_from_texts(
                iter_texts(args.inputs, max_chars=args.max_chars, doc_cap=args.doc_cap),
                vocab_size=args.vocab_size,
            )
            save_tokenizer_artifacts(tokenizer, output)
            action = "trained"
    print(f"{action} tokenizer at {output}")
    print(f"cache_dir={tokenizer_dir_for_vocab(args.vocab_size, args.cache_root)}")
    print(f"vocab_size={tokenizer.get_vocab_size()}")
