from __future__ import annotations

import json
from pathlib import Path

from chimera.report_compare_cli import main


def write_report(path: Path, *, config_name: str, train_loss: float, eval_loss: float) -> None:
    payload = {
        "config_name": config_name,
        "report": {
            "train_losses": [train_loss + 0.2, train_loss],
            "eval_after": {"loss": eval_loss, "perplexity": eval_loss + 1.0},
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_report_compare_cli_emits_text_summary(tmp_path: Path, monkeypatch, capsys) -> None:
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    write_report(left, config_name="chimera-proxy", train_loss=1.2, eval_loss=1.1)
    write_report(right, config_name="chimera-proxy-conv-gated", train_loss=1.0, eval_loss=0.9)
    monkeypatch.setattr(
        "sys.argv",
        ["chimera-report-compare", str(left), str(right)],
    )

    main()

    stdout = capsys.readouterr().out
    assert "left=chimera-proxy" in stdout
    assert "right=chimera-proxy-conv-gated" in stdout
    assert "delta_eval_after_loss=-0.20000000000000007" in stdout


def test_report_compare_cli_can_emit_json(tmp_path: Path, monkeypatch, capsys) -> None:
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    write_report(left, config_name="a", train_loss=1.5, eval_loss=1.4)
    write_report(right, config_name="b", train_loss=1.2, eval_loss=1.1)
    monkeypatch.setattr(
        "sys.argv",
        ["chimera-report-compare", str(left), str(right), "--json"],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["left_config"] == "a"
    assert payload["right_config"] == "b"
    assert payload["delta_last_train_loss"] == -0.30000000000000004
