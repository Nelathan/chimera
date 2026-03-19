from __future__ import annotations

import argparse
import json

from chimera.reports import (
    REPORTS_ROOT,
    filter_report_index,
    read_report_index,
    summarize_report_entry,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect saved Chimera run reports.")
    parser.add_argument("--report-root", default=str(REPORTS_ROOT))
    parser.add_argument("--report-kind", default=None)
    parser.add_argument("--config-name", default=None)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summaries.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    entries = read_report_index(args.report_root)
    entries = filter_report_index(
        entries,
        report_kind=args.report_kind,
        config_name=args.config_name,
    )
    entries = sorted(entries, key=lambda entry: entry["created_at_utc"], reverse=True)[: args.limit]
    summaries = [summarize_report_entry(entry) for entry in entries]

    if args.json:
        print(json.dumps(summaries, indent=2, sort_keys=True))
        return

    for summary in summaries:
        parts = [
            summary["created_at_utc"],
            summary["report_kind"],
            summary["config_name"],
        ]
        if "last_train_loss" in summary:
            parts.append(f"train={summary['last_train_loss']:.4f}")
        if "eval_after_loss" in summary:
            parts.append(f"eval={summary['eval_after_loss']:.4f}")
            parts.append(f"ppl={summary['eval_after_perplexity']:.4f}")
        parts.append(summary["report_path"])
        print(" | ".join(parts))


if __name__ == "__main__":
    main()
