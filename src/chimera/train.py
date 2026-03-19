from __future__ import annotations

from dataclasses import dataclass

from tinygrad import Tensor, nn

from chimera.model import ChimeraForwardOutput, ChimeraModel


@dataclass
class TrainStepOutput:
    loss: Tensor
    forward: ChimeraForwardOutput


def build_optimizer(
    model: ChimeraModel,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
) -> nn.optim.Optimizer:
    params = nn.state.get_parameters(model)
    return nn.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def ce_train_step(
    model: ChimeraModel,
    optimizer: nn.optim.Optimizer,
    tokens: Tensor,
    targets: Tensor,
) -> TrainStepOutput:
    prev_training = Tensor.training
    Tensor.training = True
    try:
        optimizer.zero_grad()
        loss, forward = model.loss(tokens, targets)
        loss.backward()
        optimizer.step()
    finally:
        Tensor.training = prev_training
    return TrainStepOutput(loss=loss, forward=forward)
