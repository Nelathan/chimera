from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPORTS_ROOT = Path("artifacts/reports")
REPORT_INDEX = "index.jsonl"


def slugify(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "-" for ch in value).strip("-")


def git_commit() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def default_run_name(config_name: str, report_name: str | None = None) -> str:
    if report_name is not None:
        return slugify(report_name)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return slugify(f"{timestamp}-{config_name}")


def _to_payload(report: Any) -> dict[str, Any]:
    if is_dataclass(report):
        return asdict(report)
    if isinstance(report, dict):
        return report
    raise TypeError(f"unsupported report type: {type(report)!r}")


def write_run_report(
    report: Any,
    *,
    report_kind: str,
    config_name: str,
    report_root: str | Path = REPORTS_ROOT,
    report_name: str | None = None,
) -> Path:
    root = Path(report_root) / slugify(report_kind) / slugify(config_name)
    root.mkdir(parents=True, exist_ok=True)

    stem = default_run_name(config_name, report_name=report_name)
    output = root / f"{stem}.json"
    created_at = datetime.now(UTC).isoformat()
    payload = {
        "schema_version": 1,
        "report_kind": report_kind,
        "config_name": config_name,
        "created_at_utc": created_at,
        "git_commit": git_commit(),
        "report": _to_payload(report),
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    index_entry = {
        "schema_version": 1,
        "report_kind": report_kind,
        "config_name": config_name,
        "created_at_utc": created_at,
        "git_commit": payload["git_commit"],
        "report_path": str(output),
    }
    index_path = Path(report_root) / REPORT_INDEX
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(index_entry, sort_keys=True))
        handle.write("\n")
    return output


def read_report_index(report_root: str | Path = REPORTS_ROOT) -> list[dict[str, Any]]:
    index_path = Path(report_root) / REPORT_INDEX
    if not index_path.exists():
        return []
    return [
        json.loads(line)
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def filter_report_index(
    entries: list[dict[str, Any]],
    *,
    report_kind: str | None = None,
    config_name: str | None = None,
) -> list[dict[str, Any]]:
    filtered = entries
    if report_kind is not None:
        filtered = [entry for entry in filtered if entry["report_kind"] == report_kind]
    if config_name is not None:
        filtered = [entry for entry in filtered if entry["config_name"] == config_name]
    return filtered


def load_report_payload(report_path: str | Path) -> dict[str, Any]:
    return json.loads(Path(report_path).read_text(encoding="utf-8"))


def summarize_report_entry(entry: dict[str, Any]) -> dict[str, Any]:
    payload = load_report_payload(entry["report_path"])
    report = payload["report"]
    summary = {
        "created_at_utc": entry["created_at_utc"],
        "report_kind": entry["report_kind"],
        "config_name": entry["config_name"],
        "report_path": entry["report_path"],
    }
    if "train_losses" in report and report["train_losses"]:
        summary["last_train_loss"] = report["train_losses"][-1]
    if "eval_after" in report:
        summary["eval_after_loss"] = report["eval_after"]["loss"]
        summary["eval_after_perplexity"] = report["eval_after"]["perplexity"]
    return summary


def compare_report_payloads(
    left: dict[str, Any],
    right: dict[str, Any],
) -> dict[str, Any]:
    left_report = left["report"]
    right_report = right["report"]
    comparison = {
        "left_config": left["config_name"],
        "right_config": right["config_name"],
    }
    if left_report.get("train_losses") and right_report.get("train_losses"):
        comparison["left_last_train_loss"] = left_report["train_losses"][-1]
        comparison["right_last_train_loss"] = right_report["train_losses"][-1]
        comparison["delta_last_train_loss"] = (
            right_report["train_losses"][-1] - left_report["train_losses"][-1]
        )
    if left_report.get("eval_after") and right_report.get("eval_after"):
        comparison["left_eval_after_loss"] = left_report["eval_after"]["loss"]
        comparison["right_eval_after_loss"] = right_report["eval_after"]["loss"]
        comparison["delta_eval_after_loss"] = (
            right_report["eval_after"]["loss"] - left_report["eval_after"]["loss"]
        )
        comparison["left_eval_after_perplexity"] = left_report["eval_after"]["perplexity"]
        comparison["right_eval_after_perplexity"] = right_report["eval_after"]["perplexity"]
        comparison["delta_eval_after_perplexity"] = (
            right_report["eval_after"]["perplexity"] - left_report["eval_after"]["perplexity"]
        )
    return comparison
