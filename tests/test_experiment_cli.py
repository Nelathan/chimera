from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from chimera.experiment_cli import main


@dataclass
class FakeMetrics:
    loss: float
    perplexity: float
    batches: int


@dataclass
class FakeConfig:
    name: str


@dataclass
class FakeReport:
    model_config: FakeConfig
    tokenizer_vocab_size: int
    tokenizer_dir: str
    tokenizer_created: bool
    train_losses: list[float]
    eval_before: FakeMetrics
    eval_after: FakeMetrics
    token_count: int
    document_count: int


def test_experiment_cli_emits_json_and_report_path(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    text_file = tmp_path / "docs.txt"
    text_file.write_text("alpha\nbeta\n", encoding="utf-8")
    report = FakeReport(
        model_config=FakeConfig(name="chimera-proxy"),
        tokenizer_vocab_size=300,
        tokenizer_dir=str(tmp_path / "tokenizers" / "vocab-300"),
        tokenizer_created=True,
        train_losses=[1.0, 0.9],
        eval_before=FakeMetrics(loss=1.2, perplexity=3.3, batches=1),
        eval_after=FakeMetrics(loss=1.0, perplexity=2.7, batches=1),
        token_count=42,
        document_count=2,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "chimera-local-run",
            "--config",
            "proxy",
            "--text-file",
            str(text_file),
        ],
    )
    monkeypatch.setattr(
        "chimera.experiment_cli.run_local_text_experiment",
        lambda *args, **kwargs: report,
    )
    monkeypatch.setattr(
        "chimera.experiment_cli.write_run_report",
        lambda *args, **kwargs: tmp_path / "saved.json",
    )

    main()

    stdout = capsys.readouterr().out
    assert f"report_path={tmp_path / 'saved.json'}" in stdout
    assert '"document_count": 2' in stdout
