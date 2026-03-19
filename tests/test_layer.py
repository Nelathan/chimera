from __future__ import annotations

from tinygrad import Tensor, dtypes

from chimera.modules.attn_res import AttnResState
from chimera.modules.layer import ChimeraAttentionLayer, ChimeraMambaLayer, ReLU2FFN


def test_relu2_ffn_preserves_model_dimension() -> None:
    ffn = ReLU2FFN(d_model=16, hidden_dim=32)
    x = Tensor.randn(2, 5, 16, dtype=dtypes.float32)
    out = ffn(x)
    assert out.shape == x.shape


def test_chimera_mamba_layer_updates_partial_block() -> None:
    layer = ChimeraMambaLayer(d_model=16, d_ff=32, d_state=8, expand=2, headdim=4)
    embedding = Tensor.randn(2, 5, 16, dtype=dtypes.float32)
    depth_state = AttnResState.from_embedding(embedding)

    result = layer(depth_state)

    assert result.depth_state.partial_block is not None
    assert result.depth_state.partial_block.shape == embedding.shape
    assert len(result.depth_state.blocks) == 1
    assert result.committed_block is None


def test_chimera_mamba_layer_commits_block_when_requested() -> None:
    layer = ChimeraMambaLayer(d_model=16, d_ff=32, d_state=8, expand=2, headdim=4)
    embedding = Tensor.randn(2, 5, 16, dtype=dtypes.float32)
    depth_state = AttnResState.from_embedding(embedding)

    result = layer(depth_state, commit_block=True)

    assert result.depth_state.partial_block is None
    assert result.committed_block is not None
    assert result.committed_block.shape == embedding.shape
    assert len(result.depth_state.blocks) == 2


def test_chimera_mamba_layer_accepts_mixer_state() -> None:
    layer = ChimeraMambaLayer(d_model=16, d_ff=32, d_state=8, expand=2, headdim=4)
    embedding = Tensor.randn(2, 5, 16, dtype=dtypes.float32)
    depth_state = AttnResState.from_embedding(embedding)

    first = layer(depth_state)
    second = layer(first.depth_state, mixer_state=first.mixer_state)

    assert second.mixer_state.angle_state.shape == first.mixer_state.angle_state.shape


def test_chimera_attention_layer_updates_partial_block() -> None:
    layer = ChimeraAttentionLayer(d_model=16, d_ff=32, n_q_heads=4, n_kv_heads=1, head_dim=4)
    embedding = Tensor.randn(2, 5, 16, dtype=dtypes.float32)
    depth_state = AttnResState.from_embedding(embedding)

    result = layer(depth_state, commit_block=True)

    assert result.depth_state.partial_block is None
    assert result.committed_block is not None
    assert result.committed_block.shape == embedding.shape
    assert result.mixer_state is None
