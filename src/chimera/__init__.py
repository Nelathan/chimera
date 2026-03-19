"""Chimera tinygrad research scaffold."""

from chimera.config import (
    full_config,
    full_conv_gated_config,
    proxy_config,
    proxy_conv_gated_config,
    with_attention_variant,
    with_vocab_size,
)
from chimera.experiment import LocalTextRunReport, run_local_text_experiment
from chimera.loop import evaluate_local_ce, run_local_training_loop
from chimera.model import ChimeraModel
from chimera.train import build_optimizer, ce_train_step

__all__ = [
    "ChimeraModel",
    "LocalTextRunReport",
    "build_optimizer",
    "ce_train_step",
    "evaluate_local_ce",
    "full_config",
    "full_conv_gated_config",
    "proxy_config",
    "proxy_conv_gated_config",
    "run_local_text_experiment",
    "run_local_training_loop",
    "with_attention_variant",
    "with_vocab_size",
]
