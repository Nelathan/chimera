from __future__ import annotations

from pathlib import Path

from tinygrad import Tensor

from chimera.experiment import run_local_text_experiment
from tests.helpers import build_test_config


def tiny_experiment_config():
    return build_test_config(
        name="chimera-experiment-test",
        vocab_size=300,
        d_model=8,
        n_layers=1,
        hidden_dim=16,
        inner_dim=16,
        state_dim=4,
        n_heads=2,
        block_size_layers=1,
    )


def test_local_text_experiment_reports_eval_improvement(tmp_path: Path) -> None:
    Tensor.manual_seed(24)
    texts = ["chimera local runs stay small", "chimera local runs stay small"] * 16

    report = run_local_text_experiment(
        texts,
        config=tiny_experiment_config(),
        batch_size=1,
        seq_len=6,
        steps=4,
        lr=3e-3,
        eval_batches=2,
        tokenizer_vocab_size=300,
        tokenizer_root_dir=tmp_path,
    )

    assert report.document_count == len(texts)
    assert report.token_count > 0
    assert len(report.train_losses) == 4
    assert report.model_config.vocab_size == report.tokenizer_vocab_size
    assert report.tokenizer_created is True
    assert report.eval_after.loss < report.eval_before.loss


def test_local_text_experiment_defaults_to_local_text_tokenizer_root(
    tmp_path: Path,
    monkeypatch,
) -> None:
    Tensor.manual_seed(25)
    monkeypatch.setattr("chimera.experiment.LOCAL_TEXT_TOKENIZER_ROOT", tmp_path / "local-text")

    report = run_local_text_experiment(
        ["short local corpus", "short local corpus"] * 8,
        config=tiny_experiment_config(),
        batch_size=1,
        seq_len=4,
        steps=1,
        lr=1e-3,
        eval_batches=1,
        tokenizer_vocab_size=300,
    )

    assert "local-text" in report.tokenizer_dir
