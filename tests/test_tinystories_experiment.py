from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tinygrad import Tensor

from chimera.data.tinystories import RowRange
from chimera.experiment import run_tinystories_experiment
from tests.helpers import build_test_config


def tiny_tinystories_config():
    return build_test_config(
        name="chimera-tinystories-test",
        vocab_size=300,
        d_model=8,
        n_layers=1,
        hidden_dim=16,
        inner_dim=16,
        state_dim=4,
        n_heads=2,
        block_size_layers=1,
    )


def write_fixture_parquet(output: Path, texts: list[str]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"text": texts}), output)


def test_tinystories_experiment_reports_eval_improvement(
    tmp_path: Path,
    monkeypatch,
) -> None:
    Tensor.manual_seed(26)
    texts = ["tiny story pattern"] * 32
    dataset_root = tmp_path / "dataset"
    tokenizer_root = tmp_path / "tokenizers"
    write_fixture_parquet(dataset_root / "stories.parquet", texts)

    tiny_splits = {
        "test": RowRange(0, 4),
        "val": RowRange(4, 8),
        "train": RowRange(8, 32),
    }
    monkeypatch.setattr("chimera.data.tinystories.TINYSTORIES_SPLITS", tiny_splits)
    monkeypatch.setattr(
        "chimera.experiment.ensure_tinystories_dataset",
        lambda cache_root: Path(cache_root),
    )

    report = run_tinystories_experiment(
        tiny_tinystories_config(),
        batch_size=1,
        seq_len=4,
        steps=4,
        lr=3e-3,
        eval_batches=1,
        dataset_root=dataset_root,
        tokenizer_root=tokenizer_root,
        max_tokenizer_docs=8,
        max_train_docs=8,
        max_eval_docs=4,
    )

    assert report.train_document_count == 8
    assert report.eval_document_count == 4
    assert report.tokenizer_created is True
    assert report.eval_after.loss < report.eval_before.loss
    assert report.setup_seconds >= 0.0
    assert report.train_seconds >= 0.0
    assert report.total_seconds >= report.train_seconds


def test_tinystories_experiment_collects_periodic_evals(
    tmp_path: Path,
    monkeypatch,
) -> None:
    Tensor.manual_seed(27)
    texts = ["tiny story schedule pattern"] * 32
    dataset_root = tmp_path / "dataset"
    tokenizer_root = tmp_path / "tokenizers"
    token_stream_root = tmp_path / "token-streams"
    write_fixture_parquet(dataset_root / "stories.parquet", texts)

    tiny_splits = {
        "test": RowRange(0, 4),
        "val": RowRange(4, 8),
        "train": RowRange(8, 32),
    }
    monkeypatch.setattr("chimera.data.tinystories.TINYSTORIES_SPLITS", tiny_splits)
    monkeypatch.setattr(
        "chimera.experiment.ensure_tinystories_dataset",
        lambda cache_root: Path(cache_root),
    )

    report = run_tinystories_experiment(
        tiny_tinystories_config(),
        batch_size=1,
        seq_len=4,
        steps=4,
        lr=3e-3,
        eval_batches=1,
        eval_every=2,
        warmup_steps=1,
        stable_steps=1,
        decay_steps=2,
        min_lr_scale=0.2,
        dataset_root=dataset_root,
        tokenizer_root=tokenizer_root,
        token_stream_root=token_stream_root,
        max_tokenizer_docs=8,
        max_train_docs=8,
        max_eval_docs=4,
    )

    assert len(report.train_losses) == 4
    assert len(report.periodic_evals) == 3
    assert [snapshot.step for snapshot in report.periodic_evals] == [0, 1, 3]
    assert report.periodic_evals[0].metrics.bpb > 0.0
    assert report.periodic_eval_seconds >= 0.0
