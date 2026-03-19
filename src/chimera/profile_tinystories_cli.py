from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from chimera.config import MODEL_CONFIGS
from chimera.data import TINYSTORIES_DATASET_ROOT, TINYSTORIES_TOKENIZER_ROOT
from chimera.profile import profile_tinystories_step


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile one TinyStories-backed Chimera train step."
    )
    parser.add_argument("--config", choices=tuple(MODEL_CONFIGS), default="proxy")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--tokenizer-vocab-size", type=int, default=None)
    parser.add_argument("--dataset-root", default=str(TINYSTORIES_DATASET_ROOT))
    parser.add_argument("--tokenizer-root", default=str(TINYSTORIES_TOKENIZER_ROOT))
    parser.add_argument("--train-split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--max-tokenizer-docs", type=int, default=None)
    parser.add_argument("--max-train-docs", type=int, default=32)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = profile_tinystories_step(
        MODEL_CONFIGS[args.config],
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        weight_decay=args.weight_decay,
        tokenizer_vocab_size=args.tokenizer_vocab_size,
        dataset_root=args.dataset_root,
        tokenizer_root=args.tokenizer_root,
        train_split=args.train_split,
        max_tokenizer_docs=args.max_tokenizer_docs,
        max_train_docs=args.max_train_docs,
    )
    print(json.dumps(asdict(report), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
