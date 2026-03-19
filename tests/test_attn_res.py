from __future__ import annotations

import numpy as np
from tinygrad import Tensor, dtypes, nn

from chimera.modules.attn_res import AttnResState, BlockAttnRes, block_attn_res


def test_block_attn_res_single_source_is_identity() -> None:
    block = Tensor([[[1.0, 2.0, 3.0]]], dtype=dtypes.float32)
    norm = nn.RMSNorm(3)
    norm.weight = Tensor.ones(3, dtype=dtypes.float32)
    result = block_attn_res([block], None, Tensor.zeros(3, dtype=dtypes.float32), norm)
    np.testing.assert_allclose(result.mixed.numpy(), block.numpy(), rtol=0, atol=1e-6)
    np.testing.assert_allclose(result.weights.numpy(), np.ones((1, 1, 1)), rtol=0, atol=1e-6)


def test_block_attn_res_matches_manual_softmax_mix() -> None:
    blocks = [
        Tensor([[[1.0, 0.0]]], dtype=dtypes.float32),
        Tensor([[[0.0, 2.0]]], dtype=dtypes.float32),
    ]
    partial_block = Tensor([[[2.0, 1.0]]], dtype=dtypes.float32)
    pseudo_query = Tensor([1.5, -0.5], dtype=dtypes.float32)
    norm = nn.RMSNorm(2)
    norm.weight = Tensor.ones(2, dtype=dtypes.float32)

    result = block_attn_res(blocks, partial_block, pseudo_query, norm)

    stacked = np.stack([tensor.numpy() for tensor in blocks + [partial_block]], axis=0)
    rms = np.sqrt(np.mean(np.square(stacked), axis=-1, keepdims=True) + 1e-6)
    keys = stacked / rms
    logits = (keys * pseudo_query.numpy().reshape(1, 1, 1, -1)).sum(axis=-1)
    logits = logits - logits.max(axis=0, keepdims=True)
    weights = np.exp(logits) / np.exp(logits).sum(axis=0, keepdims=True)
    expected = (weights[..., None] * stacked).sum(axis=0)

    np.testing.assert_allclose(result.weights.numpy(), weights, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result.mixed.numpy(), expected, rtol=0, atol=1e-6)


def test_block_attn_res_module_exposes_same_shapes() -> None:
    module = BlockAttnRes(d_model=4)
    module.norm.weight = Tensor.ones(4, dtype=dtypes.float32)
    module.pseudo_query = Tensor([0.1, 0.2, 0.3, 0.4], dtype=dtypes.float32)

    blocks = [Tensor.ones(2, 3, 4, dtype=dtypes.float32)]
    partial_block = Tensor.zeros(2, 3, 4, dtype=dtypes.float32)
    result = module(blocks, partial_block)

    assert result.stacked_sources.shape == (2, 2, 3, 4)
    assert result.weights.shape == (2, 2, 3)
    assert result.mixed.shape == (2, 3, 4)


def test_attn_res_state_accumulates_and_commits_blocks() -> None:
    embedding = Tensor.zeros(1, 2, 3, dtype=dtypes.float32)
    state = AttnResState.from_embedding(embedding)
    assert len(state.blocks) == 1
    assert state.partial_block is None
    assert state.sources() == [embedding]

    first_delta = Tensor.ones(1, 2, 3, dtype=dtypes.float32)
    second_delta = Tensor.ones(1, 2, 3, dtype=dtypes.float32) * 2.0
    state.accumulate(first_delta)
    state.accumulate(second_delta)

    np.testing.assert_allclose(
        state.partial_block.numpy(),
        np.full((1, 2, 3), 3.0, dtype=np.float32),
        rtol=0,
        atol=1e-6,
    )

    completed = state.finalize_block()
    np.testing.assert_allclose(completed.numpy(), np.full((1, 2, 3), 3.0, dtype=np.float32))
    assert len(state.blocks) == 2
    assert state.partial_block is None
