from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import exp, log
from time import perf_counter

import numpy as np
from tinygrad import Tensor

from chimera.data.batching import build_next_token_batch
from chimera.model import ChimeraModel
from chimera.train import build_optimizer, ce_train_step


@dataclass(frozen=True)
class LocalEvalMetrics:
    loss: float
    perplexity: float
    bpb: float
    batches: int


@dataclass
class LocalTrainMetrics:
    losses: list[float]


@dataclass(frozen=True)
class EvalSnapshot:
    step: int
    metrics: LocalEvalMetrics


@dataclass
class ScheduledTrainMetrics:
    losses: list[float]
    evals: list[EvalSnapshot]
    eval_seconds: float


@dataclass(frozen=True)
class WarmupStableDecaySchedule:
    warmup_steps: int
    stable_steps: int
    decay_steps: int
    min_lr_scale: float = 0.0

    @property
    def total_steps(self) -> int:
        return self.warmup_steps + self.stable_steps + self.decay_steps

    def lr_scale(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        stable_end = self.warmup_steps + self.stable_steps
        if step < stable_end:
            return 1.0
        if self.decay_steps <= 0:
            return self.min_lr_scale
        decay_progress = min(1.0, (step - stable_end + 1) / self.decay_steps)
        return (1.0 - decay_progress) + decay_progress * self.min_lr_scale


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
        bpb=mean_loss / log(2.0),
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
    on_step: Callable[[int, float], None] | None = None,
) -> LocalTrainMetrics:
    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    losses: list[float] = []
    max_offset = len(token_stream) - (batch_size * seq_len + 1)
    assert max_offset >= 0

    for step in range(steps):
        offset = 0 if max_offset == 0 else (step * seq_len) % (max_offset + 1)
        tokens, targets = build_next_token_batch(token_stream, batch_size, seq_len, offset=offset)
        result = ce_train_step(model, optimizer, tokens, targets)
        loss_value = float(result.loss.numpy())
        losses.append(loss_value)
        if on_step is not None:
            on_step(step, loss_value)
    return LocalTrainMetrics(losses=losses)


def run_local_training_loop_with_eval(
    model: ChimeraModel,
    train_stream: np.ndarray,
    eval_stream: np.ndarray,
    *,
    batch_size: int,
    seq_len: int,
    steps: int,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    eval_every: int,
    eval_batches: int,
    schedule: WarmupStableDecaySchedule | None = None,
    on_step: Callable[[int, float], None] | None = None,
    on_eval: Callable[[int, LocalEvalMetrics], None] | None = None,
) -> ScheduledTrainMetrics:
    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    losses: list[float] = []
    evals: list[EvalSnapshot] = []
    eval_seconds = 0.0
    max_offset = len(train_stream) - (batch_size * seq_len + 1)
    assert max_offset >= 0

    for step in range(steps):
        if schedule is not None:
            scale = schedule.lr_scale(step)
            optimizer.lr.assign([lr * scale])

        offset = 0 if max_offset == 0 else (step * seq_len) % (max_offset + 1)
        tokens, targets = build_next_token_batch(train_stream, batch_size, seq_len, offset=offset)
        result = ce_train_step(model, optimizer, tokens, targets)
        loss_value = float(result.loss.numpy())
        losses.append(loss_value)
        if on_step is not None:
            on_step(step, loss_value)
        should_eval = (
            eval_every > 0
            and (step == 0 or (step + 1) % eval_every == 0 or step == steps - 1)
        )
        if should_eval:
            eval_started = perf_counter()
            metrics = evaluate_local_ce(
                model,
                token_stream=eval_stream,
                batch_size=batch_size,
                seq_len=seq_len,
                max_batches=eval_batches,
            )
            eval_seconds += perf_counter() - eval_started
            snapshot = EvalSnapshot(step=step, metrics=metrics)
            evals.append(snapshot)
            if on_eval is not None:
                on_eval(step, metrics)
    return ScheduledTrainMetrics(losses=losses, evals=evals, eval_seconds=eval_seconds)
