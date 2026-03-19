from __future__ import annotations

from dataclasses import dataclass
from math import exp

import numpy as np
from tinygrad import Tensor

from chimera.data.batching import build_next_token_batch
from chimera.model import ChimeraModel
from chimera.train import build_optimizer, ce_train_step


@dataclass(frozen=True)
class LocalEvalMetrics:
    loss: float
    perplexity: float
    batches: int


@dataclass
class LocalTrainMetrics:
    losses: list[float]


def _batch_offsets(max_offset: int, seq_len: int) -> list[int]:
    offsets = list(range(0, max_offset + 1, seq_len))
    if offsets[-1] != max_offset:
        offsets.append(max_offset)
    return offsets


def evaluate_local_ce(
    model: ChimeraModel,
    token_stream: np.ndarray,
    batch_size: int,
    seq_len: int,
    max_batches: int | None = None,
) -> LocalEvalMetrics:
    max_offset = len(token_stream) - (batch_size * seq_len + 1)
    assert max_offset >= 0

    offsets = _batch_offsets(max_offset=max_offset, seq_len=seq_len)
    if max_batches is not None:
        offsets = offsets[:max_batches]

    prev_training = Tensor.training
    Tensor.training = False
    try:
        total_loss = 0.0
        for offset in offsets:
            tokens, targets = build_next_token_batch(
                token_stream,
                batch_size,
                seq_len,
                offset=offset,
            )
            loss, _ = model.loss(tokens, targets)
            total_loss += float(loss.numpy())
    finally:
        Tensor.training = prev_training

    mean_loss = total_loss / len(offsets)
    return LocalEvalMetrics(
        loss=mean_loss,
        perplexity=exp(mean_loss),
        batches=len(offsets),
    )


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
