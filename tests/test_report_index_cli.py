from __future__ import annotations

import json
from pathlib import Path

from chimera.report_index_cli import main


def write_report(root: Path, *, report_kind: str, config_name: str, name: str, loss: float) -> Path:
    report_dir = root / report_kind / config_name
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{name}.json"
    payload = {
        "report": {
            "train_losses": [loss + 0.1, loss],
            "eval_after": {"loss": loss, "perplexity": loss + 1.0},
        }
    }
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    return report_path


def test_report_index_cli_lists_latest_summaries(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    first = write_report(
        tmp_path,
        report_kind="tinystories",
        config_name="chimera-proxy",
        name="first",
        loss=1.2,
    )
    second = write_report(
        tmp_path,
        report_kind="tinystories",
        config_name="chimera-proxy-conv-gated",
        name="second",
        loss=0.9,
    )
    index_path = tmp_path / "index.jsonl"
    index_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "created_at_utc": "2026-03-19T00:00:00+00:00",
                        "report_kind": "tinystories",
                        "config_name": "chimera-proxy",
                        "report_path": str(first),
                    }
                ),
                json.dumps(
                    {
                        "created_at_utc": "2026-03-19T01:00:00+00:00",
                        "report_kind": "tinystories",
                        "config_name": "chimera-proxy-conv-gated",
                        "report_path": str(second),
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "chimera-report-index",
            "--report-root",
            str(tmp_path),
            "--report-kind",
            "tinystories",
            "--limit",
            "1",
        ],
    )

    main()

    stdout = capsys.readouterr().out
    assert "chimera-proxy-conv-gated" in stdout
    assert str(second) in stdout


def test_report_index_cli_can_emit_json(tmp_path: Path, monkeypatch, capsys) -> None:
    report = write_report(
        tmp_path,
        report_kind="local-text",
        config_name="chimera-proxy",
        name="first",
        loss=1.1,
    )
    (tmp_path / "index.jsonl").write_text(
        json.dumps(
            {
                "created_at_utc": "2026-03-19T00:00:00+00:00",
                "report_kind": "local-text",
                "config_name": "chimera-proxy",
                "report_path": str(report),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "chimera-report-index",
            "--report-root",
            str(tmp_path),
            "--json",
        ],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["config_name"] == "chimera-proxy"
    assert payload[0]["eval_after_loss"] == 1.1
