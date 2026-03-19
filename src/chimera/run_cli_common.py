from __future__ import annotations

import argparse

from chimera.reports import REPORTS_ROOT
from chimera.telemetry import TrackerSettings, resolve_tracker_backend


def add_report_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--report-root",
        default=str(REPORTS_ROOT),
        help="Root directory for saved JSON run reports.",
    )
    parser.add_argument(
        "--report-name",
        default=None,
        help="Optional filename stem for the saved run report.",
    )
    parser.add_argument(
        "--no-save-report",
        action="store_true",
        help="Print the JSON report without writing an artifact to disk.",
    )


def add_tracker_args(
    parser: argparse.ArgumentParser,
    *,
    default_tracker: str,
    allow_auto: bool,
) -> None:
    choices = ("auto", "none", "trackio", "wandb") if allow_auto else ("none", "trackio", "wandb")
    parser.add_argument(
        "--tracker",
        choices=choices,
        default=default_tracker,
        help="Observability backend for this run.",
    )
    parser.add_argument("--tracker-project", default="chimera")
    parser.add_argument("--tracker-group", default=None)


def tracker_settings_from_args(
    args,
    *,
    run_name: str,
    resolve_auto: bool,
) -> TrackerSettings:
    backend = resolve_tracker_backend(args.tracker) if resolve_auto else args.tracker
    return TrackerSettings(
        backend=backend,
        project=args.tracker_project,
        run_name=run_name,
        group=args.tracker_group,
    )
