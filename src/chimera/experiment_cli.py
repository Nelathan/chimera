from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from chimera.config import MODEL_CONFIGS
from chimera.experiment import run_local_text_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a short local Chimera text experiment.")
    parser.add_argument("--config", choices=tuple(MODEL_CONFIGS), default="proxy")
    parser.add_argument(
        "--text-file",
        required=True,
        help="UTF-8 text file with one document per line.",
    )
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument(
        "--tokenizer-vocab-size",
        type=int,
        default=None,
        help="Override the tokenizer target vocab size for small local tests.",
    )
    parser.add_argument(
        "--tokenizer-root",
        default=None,
        help="Optional root directory for cached tokenizers.",
    )
    return parser


def load_texts(text_file: str) -> list[str]:
    return Path(text_file).read_text(encoding="utf-8").splitlines()


def main() -> None:
    args = build_parser().parse_args()
    report = run_local_text_experiment(
        load_texts(args.text_file),
        config=MODEL_CONFIGS[args.config],
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        steps=args.steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        eval_batches=args.eval_batches,
        tokenizer_vocab_size=args.tokenizer_vocab_size,
        tokenizer_root_dir=args.tokenizer_root,
    )
    print(json.dumps(asdict(report), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
