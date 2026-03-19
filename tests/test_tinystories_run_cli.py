from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from chimera.tinystories_run_cli import main


@dataclass
class FakeMetrics:
    loss: float
    perplexity: float
    bpb: float
    batches: int


@dataclass
class FakeEvalSnapshot:
    step: int
    metrics: FakeMetrics


@dataclass
class FakeConfig:
    name: str


@dataclass
class FakeReport:
    model_config: FakeConfig
    dataset_root: str
    train_split: str
    eval_split: str
    tokenizer_vocab_size: int
    tokenizer_dir: str
    tokenizer_created: bool
    train_losses: list[float]
    periodic_evals: list[FakeEvalSnapshot]
    eval_before: FakeMetrics
    eval_after: FakeMetrics
    train_token_count: int
    eval_token_count: int
    train_document_count: int
    eval_document_count: int
    setup_seconds: float
    train_seconds: float
    eval_before_seconds: float
    periodic_eval_seconds: float
    eval_after_seconds: float
    total_seconds: float


def test_tinystories_run_cli_emits_json_report(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    dataset_root = tmp_path / "dataset"
    tokenizer_root = tmp_path / "tokenizers"
    report = FakeReport(
        model_config=FakeConfig(name="chimera-proxy"),
        dataset_root=str(dataset_root),
        train_split="train",
        eval_split="val",
        tokenizer_vocab_size=300,
        tokenizer_dir=str(tokenizer_root / "vocab-300"),
        tokenizer_created=True,
        train_losses=[1.0, 0.9],
        periodic_evals=[
            FakeEvalSnapshot(
                step=0,
                metrics=FakeMetrics(loss=1.1, perplexity=3.0, bpb=1.6, batches=1),
            )
        ],
        eval_before=FakeMetrics(loss=1.2, perplexity=3.3, bpb=1.7, batches=1),
        eval_after=FakeMetrics(loss=1.0, perplexity=2.7, bpb=1.4, batches=1),
        train_token_count=64,
        eval_token_count=16,
        train_document_count=8,
        eval_document_count=4,
        setup_seconds=0.1,
        train_seconds=0.2,
        eval_before_seconds=0.3,
        periodic_eval_seconds=0.4,
        eval_after_seconds=0.5,
        total_seconds=1.5,
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "chimera-run-tinystories",
            "--config",
            "proxy",
            "--dataset-root",
            str(dataset_root),
            "--tokenizer-root",
            str(tokenizer_root),
            "--steps",
            "2",
            "--eval-every",
            "1",
            "--warmup-steps",
            "1",
            "--stable-steps",
            "1",
            "--decay-steps",
            "1",
            "--min-lr-scale",
            "0.2",
            "--log-every",
            "5",
        ],
    )
    captured_kwargs = {}

    def fake_run(*args, **kwargs):
        captured_kwargs.update(kwargs)
        return report

    monkeypatch.setattr(
        "chimera.tinystories_run_cli.run_tinystories_experiment",
        fake_run,
    )
    monkeypatch.setattr(
        "chimera.tinystories_run_cli.write_run_report",
        lambda *args, **kwargs: tmp_path / "saved.json",
    )

    main()

    stdout = capsys.readouterr().out
    assert f"report_path={tmp_path / 'saved.json'}" in stdout
    assert '"train_document_count": 8' in stdout
    assert f'"dataset_root": "{dataset_root}"' in stdout
    assert captured_kwargs["eval_every"] == 1
    assert captured_kwargs["warmup_steps"] == 1
    assert captured_kwargs["stable_steps"] == 1
    assert captured_kwargs["decay_steps"] == 1
    assert captured_kwargs["min_lr_scale"] == 0.2
    assert captured_kwargs["log_every"] == 5
