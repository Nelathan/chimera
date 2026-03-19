from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from chimera.reports import (
    compare_report_payloads,
    filter_report_index,
    read_report_index,
    summarize_report_entry,
    write_run_report,
)


@dataclass(frozen=True)
class DummyReport:
    loss: float
    perplexity: float


def test_write_run_report_persists_metadata_and_payload(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr("chimera.reports.git_commit", lambda: "deadbeef")
    report_path = write_run_report(
        DummyReport(loss=1.23, perplexity=3.41),
        report_kind="tiny stories",
        config_name="chimera-proxy-conv-gated",
        report_root=tmp_path,
        report_name="first run",
    )

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    index_lines = (tmp_path / "index.jsonl").read_text(encoding="utf-8").splitlines()
    index_payload = json.loads(index_lines[0])
    assert report_path == tmp_path / "tiny-stories" / "chimera-proxy-conv-gated" / "first-run.json"
    assert payload["git_commit"] == "deadbeef"
    assert payload["report_kind"] == "tiny stories"
    assert payload["config_name"] == "chimera-proxy-conv-gated"
    assert payload["report"]["loss"] == 1.23
    assert index_payload["report_path"] == str(report_path)


def test_report_index_helpers_filter_and_summarize(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("chimera.reports.git_commit", lambda: "deadbeef")
    first = write_run_report(
        {
            "train_losses": [1.4, 1.2],
            "eval_after": {"loss": 1.1, "perplexity": 3.0},
        },
        report_kind="tinystories",
        config_name="chimera-proxy",
        report_root=tmp_path,
        report_name="first",
    )
    write_run_report(
        {"train_losses": [1.3, 1.0]},
        report_kind="local-text",
        config_name="chimera-proxy",
        report_root=tmp_path,
        report_name="second",
    )

    entries = read_report_index(tmp_path)
    filtered = filter_report_index(entries, report_kind="tinystories")
    summary = summarize_report_entry(filtered[0])

    assert len(entries) == 2
    assert len(filtered) == 1
    assert filtered[0]["report_path"] == str(first)
    assert summary["eval_after_loss"] == 1.1
    assert summary["last_train_loss"] == 1.2


def test_compare_report_payloads_reports_train_and_eval_deltas() -> None:
    comparison = compare_report_payloads(
        {
            "config_name": "a",
            "report": {
                "train_losses": [1.3, 1.2],
                "eval_after": {"loss": 1.1, "perplexity": 3.0},
            },
        },
        {
            "config_name": "b",
            "report": {
                "train_losses": [1.1, 1.0],
                "eval_after": {"loss": 0.9, "perplexity": 2.5},
            },
        },
    )

    assert comparison["left_config"] == "a"
    assert comparison["right_config"] == "b"
    assert comparison["delta_last_train_loss"] == -0.19999999999999996
    assert comparison["delta_eval_after_loss"] == -0.20000000000000007
