from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

LayerKind = Literal["mamba", "conv_attn"]
AttentionVariant = Literal["gqa", "conv_gated_gqa"]


@dataclass(frozen=True)
class MambaConfig:
    inner_dim: int
    state_dim: int
    n_heads: int
    mimo_rank: int


@dataclass(frozen=True)
class ConvGateAttentionConfig:
    variant: AttentionVariant
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    conv_block: int
    conv_channels: int


@dataclass(frozen=True)
class AttnResConfig:
    block_size_layers: int
    compressed_channels: int


@dataclass(frozen=True)
class FeedForwardConfig:
    hidden_dim: int
    activation: Literal["relu2"]


@dataclass(frozen=True)
class ModelConfig:
    name: str
    vocab_size: int
    d_model: int
    n_layers: int
    layer_pattern: tuple[LayerKind, ...]
    mamba: MambaConfig
    conv_attn: ConvGateAttentionConfig
    attn_res: AttnResConfig
    ffn: FeedForwardConfig

    @property
    def head_dim(self) -> int:
        return self.conv_attn.head_dim


def build_layer_pattern(repeats: int) -> tuple[LayerKind, ...]:
    return ("mamba", "mamba", "mamba", "conv_attn") * repeats


def with_attention_variant(
    config: ModelConfig,
    variant: AttentionVariant,
    *,
    conv_block: int | None = None,
    conv_channels: int | None = None,
    name_suffix: str | None = None,
) -> ModelConfig:
    conv_attn = replace(
        config.conv_attn,
        variant=variant,
        conv_block=config.conv_attn.conv_block if conv_block is None else conv_block,
        conv_channels=config.conv_attn.conv_channels if conv_channels is None else conv_channels,
    )
    name = config.name if name_suffix is None else f"{config.name}-{name_suffix}"
    return replace(config, name=name, conv_attn=conv_attn)


def with_vocab_size(
    config: ModelConfig,
    vocab_size: int,
    *,
    name_suffix: str | None = None,
) -> ModelConfig:
    name = config.name if name_suffix is None else f"{config.name}-{name_suffix}"
    return replace(config, name=name, vocab_size=vocab_size)


def full_config() -> ModelConfig:
    return ModelConfig(
        name="chimera-full",
        vocab_size=50_000,
        d_model=512,
        n_layers=64,
        layer_pattern=build_layer_pattern(16),
        mamba=MambaConfig(inner_dim=1024, state_dim=64, n_heads=16, mimo_rank=4),
        conv_attn=ConvGateAttentionConfig(
            variant="gqa",
            n_q_heads=8,
            n_kv_heads=1,
            head_dim=64,
            conv_block=8,
            conv_channels=4,
        ),
        attn_res=AttnResConfig(block_size_layers=8, compressed_channels=2),
        ffn=FeedForwardConfig(hidden_dim=2048, activation="relu2"),
    )


def proxy_config() -> ModelConfig:
    return ModelConfig(
        name="chimera-proxy",
        vocab_size=16_000,
        d_model=128,
        n_layers=32,
        layer_pattern=build_layer_pattern(8),
        mamba=MambaConfig(inner_dim=256, state_dim=16, n_heads=4, mimo_rank=2),
        conv_attn=ConvGateAttentionConfig(
            variant="gqa",
            n_q_heads=4,
            n_kv_heads=1,
            head_dim=32,
            conv_block=8,
            conv_channels=4,
        ),
        attn_res=AttnResConfig(block_size_layers=4, compressed_channels=2),
        ffn=FeedForwardConfig(hidden_dim=512, activation="relu2"),
    )


def full_conv_gated_config() -> ModelConfig:
    return with_attention_variant(full_config(), "conv_gated_gqa", name_suffix="conv-gated")


def proxy_conv_gated_config() -> ModelConfig:
    return with_attention_variant(proxy_config(), "conv_gated_gqa", name_suffix="conv-gated")


MODEL_CONFIGS = {
    "full": full_config(),
    "full-conv-gated": full_conv_gated_config(),
    "proxy": proxy_config(),
    "proxy-conv-gated": proxy_conv_gated_config(),
}
