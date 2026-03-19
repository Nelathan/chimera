from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chimera.data.batching import build_next_token_batch
from chimera.model import ChimeraModel
from chimera.train import build_optimizer, ce_train_step


@dataclass
class LocalTrainMetrics:
    losses: list[float]


def run_local_training_loop(
    model: ChimeraModel,
    token_stream: np.ndarray,
    batch_size: int,
    seq_len: int,
    steps: int,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
) -> LocalTrainMetrics:
    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    losses: list[float] = []
    max_offset = len(token_stream) - (batch_size * seq_len + 1)
    assert max_offset >= 0

    for step in range(steps):
        offset = 0 if max_offset == 0 else (step * seq_len) % (max_offset + 1)
        tokens, targets = build_next_token_batch(token_stream, batch_size, seq_len, offset=offset)
        result = ce_train_step(model, optimizer, tokens, targets)
        losses.append(float(result.loss.numpy()))
    return LocalTrainMetrics(losses=losses)

