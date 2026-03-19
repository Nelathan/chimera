"""Chimera tinygrad research scaffold."""

from chimera.config import full_config, proxy_config
from chimera.loop import run_local_training_loop
from chimera.model import ChimeraModel
from chimera.train import build_optimizer, ce_train_step

__all__ = [
    "ChimeraModel",
    "build_optimizer",
    "ce_train_step",
    "full_config",
    "proxy_config",
    "run_local_training_loop",
]
