"""Chimera tinygrad research scaffold."""

from chimera.config import (
    full_config,
    full_conv_gated_config,
    proxy_config,
    proxy_conv_gated_config,
    with_attention_variant,
    with_vocab_size,
)
from chimera.experiment import (
    LocalTextRunReport,
    TinyStoriesRunReport,
    run_local_text_experiment,
    run_tinystories_experiment,
)
from chimera.loop import evaluate_local_ce, run_local_training_loop
from chimera.model import ChimeraModel
from chimera.profile import (
    ForwardProfile,
    LayerProfile,
    TinyStoriesProfileReport,
    TrainStepProfile,
    profile_model_forward,
    profile_tinystories_step,
    profile_train_step,
)
from chimera.reports import REPORTS_ROOT, default_run_name, write_run_report
from chimera.telemetry import TrackerSettings, create_tracker
from chimera.train import build_optimizer, ce_train_step

__all__ = [
    "ChimeraModel",
    "ForwardProfile",
    "LayerProfile",
    "LocalTextRunReport",
    "TinyStoriesRunReport",
    "TinyStoriesProfileReport",
    "TrainStepProfile",
    "build_optimizer",
    "ce_train_step",
    "evaluate_local_ce",
    "full_config",
    "full_conv_gated_config",
    "proxy_config",
    "proxy_conv_gated_config",
    "profile_model_forward",
    "profile_tinystories_step",
    "profile_train_step",
    "REPORTS_ROOT",
    "TrackerSettings",
    "run_local_text_experiment",
    "run_tinystories_experiment",
    "run_local_training_loop",
    "create_tracker",
    "default_run_name",
    "write_run_report",
    "with_attention_variant",
    "with_vocab_size",
]
