from __future__ import annotations

import argparse

from chimera.data.tinystories import (
    TINYSTORIES_DATASET_ROOT,
    ensure_tinystories_dataset,
    ensure_tinystories_tokenizer,
)
from chimera.data.tokenizer import TINYSTORIES_TOKENIZER_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare TinyStories GPT-4 clean artifacts.")
    parser.add_argument(
        "--dataset-root",
        default=str(TINYSTORIES_DATASET_ROOT),
        help="Repo-local TinyStories dataset snapshot directory.",
    )
    parser.add_argument(
        "--tokenizer-root",
        default=str(TINYSTORIES_TOKENIZER_ROOT),
        help="Repo-local TinyStories tokenizer cache root.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="If set, ensure the canonical TinyStories tokenizer for this vocab size exists.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset_root = ensure_tinystories_dataset(cache_root=args.dataset_root)
    print(f"dataset_root={dataset_root}")
    if args.vocab_size is None:
        return

    artifact = ensure_tinystories_tokenizer(
        args.vocab_size,
        dataset_root=dataset_root,
        tokenizer_root=args.tokenizer_root,
    )
    action = "trained" if artifact.created else "loaded"
    print(f"tokenizer_{action}={artifact.directory}")
    print(f"tokenizer_vocab_size={artifact.tokenizer.get_vocab_size()}")


if __name__ == "__main__":
    main()
