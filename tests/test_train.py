from __future__ import annotations

from tinygrad import Tensor, dtypes

from chimera.model import ChimeraModel
from chimera.train import build_optimizer, ce_train_step
from tests.helpers import build_test_config


def mamba_only_train_config():
    return build_test_config(
        name="chimera-train-test",
        vocab_size=64,
        d_model=16,
        n_layers=4,
        hidden_dim=32,
        inner_dim=32,
        state_dim=8,
        n_heads=4,
        block_size_layers=2,
    )


def test_ce_train_step_runs_and_updates_parameters() -> None:
    Tensor.manual_seed(13)
    model = ChimeraModel(mamba_only_train_config())
    optimizer = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    tokens = Tensor([[1, 2, 3], [4, 5, 6]], dtype=dtypes.int32)
    targets = Tensor([[2, 3, 4], [5, 6, 7]], dtype=dtypes.int32)

    before = model.embedding.weight.numpy().copy()
    result = ce_train_step(model, optimizer, tokens, targets)
    after = model.embedding.weight.numpy()

    assert result.loss.shape == ()
    assert result.forward.logits.shape == (2, 3, 64)
    assert ((before - after) ** 2).sum() > 0.0


def test_build_optimizer_collects_model_parameters() -> None:
    model = ChimeraModel(mamba_only_train_config())
    optimizer = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    assert len(optimizer.params) > 0
