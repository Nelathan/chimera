from __future__ import annotations

import argparse
import json

from chimera.reports import compare_report_payloads, load_report_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare two saved Chimera run reports.")
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON comparison output.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    comparison = compare_report_payloads(
        load_report_payload(args.left),
        load_report_payload(args.right),
    )
    if args.json:
        print(json.dumps(comparison, indent=2, sort_keys=True))
        return

    print(f"left={comparison['left_config']}")
    print(f"right={comparison['right_config']}")
    for key in (
        "left_last_train_loss",
        "right_last_train_loss",
        "delta_last_train_loss",
        "left_eval_after_loss",
        "right_eval_after_loss",
        "delta_eval_after_loss",
        "left_eval_after_perplexity",
        "right_eval_after_perplexity",
        "delta_eval_after_perplexity",
    ):
        if key in comparison:
            print(f"{key}={comparison[key]}")


if __name__ == "__main__":
    main()
