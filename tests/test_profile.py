from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tinygrad import Tensor, dtypes

from chimera.config import ModelConfig
from chimera.data.tinystories import RowRange
from chimera.model import ChimeraModel
from chimera.profile import profile_model_forward, profile_tinystories_step, profile_train_step
from tests.helpers import build_test_config


def mixed_profile_config() -> ModelConfig:
    config = build_test_config(
        name="chimera-profile-test",
        vocab_size=64,
        d_model=8,
        n_layers=4,
        hidden_dim=16,
        inner_dim=16,
        state_dim=4,
        n_heads=2,
        block_size_layers=2,
    )
    return ModelConfig(
        name=config.name,
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        n_layers=config.n_layers,
        layer_pattern=("mamba", "conv_attn", "mamba", "conv_attn"),
        mamba=config.mamba,
        conv_attn=config.conv_attn,
        attn_res=config.attn_res,
        ffn=config.ffn,
    )


def write_fixture_parquet(output: Path, texts: list[str]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"text": texts}), output)


def test_profile_model_forward_reports_mamba_and_attention_layers() -> None:
    Tensor.manual_seed(31)
    model = ChimeraModel(mixed_profile_config())
    tokens = Tensor([[1, 2, 3, 4]], dtype=dtypes.int32)

    profile = profile_model_forward(model, tokens)

    kinds = [entry.kind for entry in profile.entries]
    assert kinds[0] == "embedding"
    assert "mamba" in kinds
    assert "conv_attn" in kinds
    assert kinds[-1] == "lm_head"
    assert profile.total_seconds >= 0.0


def test_profile_train_step_reports_time_breakdown() -> None:
    Tensor.manual_seed(32)
    model = ChimeraModel(mixed_profile_config())
    tokens = Tensor([[1, 2, 3, 4]], dtype=dtypes.int32)
    targets = Tensor([[2, 3, 4, 5]], dtype=dtypes.int32)

    profile = profile_train_step(model, tokens, targets, lr=3e-3, weight_decay=0.0)

    assert profile.loss > 0.0
    assert profile.forward_seconds >= 0.0
    assert profile.loss_seconds >= 0.0
    assert profile.backward_seconds >= 0.0
    assert profile.optimizer_seconds >= 0.0
    assert profile.total_seconds >= profile.forward_seconds


def test_profile_tinystories_step_uses_cached_fixture_data(
    tmp_path: Path,
    monkeypatch,
) -> None:
    Tensor.manual_seed(33)
    texts = ["tiny story profile"] * 32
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
        "chimera.profile.ensure_tinystories_dataset",
        lambda cache_root: Path(cache_root),
    )

    report = profile_tinystories_step(
        build_test_config(
            name="chimera-profile-tinystories-test",
            vocab_size=300,
            d_model=8,
            n_layers=1,
            hidden_dim=16,
            inner_dim=16,
            state_dim=4,
            n_heads=2,
            block_size_layers=1,
        ),
        batch_size=1,
        seq_len=4,
        lr=3e-3,
        weight_decay=0.0,
        dataset_root=dataset_root,
        tokenizer_root=tokenizer_root,
        token_stream_root=token_stream_root,
        max_tokenizer_docs=8,
        max_train_docs=8,
    )

    assert report.train_document_count == 8
    assert report.train_token_count > 0
    assert report.forward_profile.total_seconds >= 0.0
    assert report.train_step_profile.total_seconds >= 0.0
