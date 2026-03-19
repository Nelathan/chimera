from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from chimera.config import MODEL_CONFIGS
from chimera.data import TINYSTORIES_DATASET_ROOT, TINYSTORIES_TOKENIZER_ROOT
from chimera.experiment import run_tinystories_experiment
from chimera.reports import default_run_name, write_run_report
from chimera.run_cli_common import add_report_args, add_tracker_args, tracker_settings_from_args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a short TinyStories-backed Chimera experiment."
    )
    parser.add_argument("--config", choices=tuple(MODEL_CONFIGS), default="proxy")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--stable-steps", type=int, default=0)
    parser.add_argument("--decay-steps", type=int, default=0)
    parser.add_argument("--min-lr-scale", type=float, default=0.0)
    parser.add_argument("--tokenizer-vocab-size", type=int, default=None)
    parser.add_argument("--dataset-root", default=str(TINYSTORIES_DATASET_ROOT))
    parser.add_argument("--tokenizer-root", default=str(TINYSTORIES_TOKENIZER_ROOT))
    parser.add_argument("--train-split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--eval-split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--max-tokenizer-docs", type=int, default=None)
    parser.add_argument("--max-train-docs", type=int, default=512)
    parser.add_argument("--max-eval-docs", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=1)
    add_report_args(parser)
    add_tracker_args(parser, default_tracker="auto", allow_auto=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = MODEL_CONFIGS[args.config]
    run_name = default_run_name(config.name, report_name=args.report_name)
    report = run_tinystories_experiment(
        config,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        steps=args.steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        eval_batches=args.eval_batches,
        eval_every=args.eval_every,
        warmup_steps=args.warmup_steps,
        stable_steps=args.stable_steps,
        decay_steps=args.decay_steps,
        min_lr_scale=args.min_lr_scale,
        tokenizer_vocab_size=args.tokenizer_vocab_size,
        dataset_root=args.dataset_root,
        tokenizer_root=args.tokenizer_root,
        train_split=args.train_split,
        eval_split=args.eval_split,
        max_tokenizer_docs=args.max_tokenizer_docs,
        max_train_docs=args.max_train_docs,
        max_eval_docs=args.max_eval_docs,
        log_every=args.log_every,
        tracker_settings=tracker_settings_from_args(
            args,
            run_name=run_name,
            resolve_auto=True,
        ),
    )
    if not args.no_save_report:
        report_path = write_run_report(
            report,
            report_kind="tinystories",
            config_name=report.model_config.name,
            report_root=args.report_root,
            report_name=run_name,
        )
        print(f"report_path={report_path}")
    print(json.dumps(asdict(report), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
