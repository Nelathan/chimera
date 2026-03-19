from __future__ import annotations

from tinygrad import Tensor, dtypes

from chimera.config import ModelConfig
from chimera.model import ChimeraModel
from tests.helpers import build_test_config


def mamba_only_test_config() -> ModelConfig:
    return build_test_config(
        name="chimera-test-mamba-only",
        vocab_size=64,
        d_model=16,
        n_layers=4,
        hidden_dim=32,
        inner_dim=32,
        state_dim=8,
        n_heads=4,
        block_size_layers=2,
    )


def test_model_forward_shapes() -> None:
    model = ChimeraModel(mamba_only_test_config())
    tokens = Tensor([[1, 2, 3], [4, 5, 6]], dtype=dtypes.int32)
    output = model(tokens)
    assert output.logits.shape == (2, 3, 64)
    assert output.hidden.shape == (2, 3, 16)
    assert len(output.mixer_states) == 4


def test_model_loss_runs() -> None:
    model = ChimeraModel(mamba_only_test_config())
    tokens = Tensor([[1, 2, 3], [4, 5, 6]], dtype=dtypes.int32)
    targets = Tensor([[2, 3, 4], [5, 6, 7]], dtype=dtypes.int32)
    loss, output = model.loss(tokens, targets)
    assert loss.shape == ()
    assert output.logits.shape == (2, 3, 64)


def test_model_chunked_forward_matches_full_forward_with_mixer_state() -> None:
    Tensor.manual_seed(11)
    model = ChimeraModel(mamba_only_test_config())
    tokens = Tensor([[1, 2, 3, 4]], dtype=dtypes.int32)

    full = model(tokens)
    first = model(tokens[:, :2])
    second = model(tokens[:, 2:], mixer_states=first.mixer_states)

    stitched = first.logits.cat(second.logits, dim=1)
    assert stitched.shape == full.logits.shape
    assert stitched.sub(full.logits).abs().max().numpy().item() < 1e-5


def test_model_rejects_unimplemented_layer_kinds() -> None:
    config = mamba_only_test_config()
    config = ModelConfig(
        name=config.name,
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        n_layers=config.n_layers,
        layer_pattern=("mamba", "weird", "mamba", "mamba"),
        mamba=config.mamba,
        conv_attn=config.conv_attn,
        attn_res=config.attn_res,
        ffn=config.ffn,
    )
    try:
        ChimeraModel(config)
    except NotImplementedError as exc:
        assert "weird" in str(exc)
    else:
        raise AssertionError("expected NotImplementedError for unknown layer kind")


def test_model_supports_mixed_mamba_and_attention_layers() -> None:
    config = mamba_only_test_config()
    config = ModelConfig(
        name=config.name,
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        n_layers=config.n_layers,
        layer_pattern=("mamba", "conv_attn", "mamba", "conv_attn"),
        mamba=config.mamba,
        conv_attn=config.conv_attn,
        attn_res=config.attn_res,
        ffn=config.ffn,
    )
    model = ChimeraModel(config)
    tokens = Tensor([[1, 2, 3]], dtype=dtypes.int32)
    output = model(tokens)
    assert output.logits.shape == (1, 3, config.vocab_size)


def test_model_supports_conv_gated_attention_variant() -> None:
    config = mamba_only_test_config()
    config = ModelConfig(
        name=config.name,
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        n_layers=config.n_layers,
        layer_pattern=("mamba", "conv_attn", "mamba", "conv_attn"),
        mamba=config.mamba,
        conv_attn=type(config.conv_attn)(
            variant="conv_gated_gqa",
            n_q_heads=config.conv_attn.n_q_heads,
            n_kv_heads=config.conv_attn.n_kv_heads,
            head_dim=config.conv_attn.head_dim,
            conv_block=config.conv_attn.conv_block,
            conv_channels=config.conv_attn.conv_channels,
        ),
        attn_res=config.attn_res,
        ffn=config.ffn,
    )
    model = ChimeraModel(config)
    tokens = Tensor([[1, 2, 3]], dtype=dtypes.int32)
    output = model(tokens)
    assert output.logits.shape == (1, 3, config.vocab_size)
