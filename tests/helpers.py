from __future__ import annotations

from chimera.config import (
    AttnResConfig,
    ConvGateAttentionConfig,
    FeedForwardConfig,
    MambaConfig,
    ModelConfig,
)


def build_test_config(
    *,
    name: str,
    vocab_size: int,
    d_model: int,
    n_layers: int,
    hidden_dim: int,
    inner_dim: int,
    state_dim: int,
    n_heads: int,
    block_size_layers: int,
    attention_variant: str = "gqa",
) -> ModelConfig:
    return ModelConfig(
        name=name,
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        layer_pattern=("mamba",) * n_layers,
        mamba=MambaConfig(
            inner_dim=inner_dim,
            state_dim=state_dim,
            n_heads=n_heads,
            mimo_rank=1,
        ),
        conv_attn=ConvGateAttentionConfig(
            variant=attention_variant,
            n_q_heads=1,
            n_kv_heads=1,
            head_dim=d_model,
            conv_block=8,
            conv_channels=4,
        ),
        attn_res=AttnResConfig(block_size_layers=block_size_layers, compressed_channels=2),
        ffn=FeedForwardConfig(hidden_dim=hidden_dim, activation="relu2"),
    )
