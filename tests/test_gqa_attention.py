from __future__ import annotations

import numpy as np
from tinygrad import Tensor, dtypes

from chimera.modules.gqa_attention import ConvGatedGQAAttention, PlainGQAAttention


def test_gqa_attention_preserves_shape() -> None:
    attn = PlainGQAAttention(d_model=16, n_q_heads=4, n_kv_heads=1, head_dim=4)
    x = Tensor.randn(2, 5, 16, dtype=dtypes.float32)
    y = attn(x)
    assert y.shape == x.shape


def test_gqa_attention_is_causal() -> None:
    Tensor.manual_seed(5)
    attn = PlainGQAAttention(d_model=16, n_q_heads=4, n_kv_heads=2, head_dim=4)
    prefix = Tensor.randn(1, 4, 16, dtype=dtypes.float32)
    suffix_a = Tensor.randn(1, 1, 16, dtype=dtypes.float32)
    suffix_b = Tensor.randn(1, 1, 16, dtype=dtypes.float32)

    out_a = attn(prefix.cat(suffix_a, dim=1)).numpy()
    out_b = attn(prefix.cat(suffix_b, dim=1)).numpy()

    np.testing.assert_allclose(out_a[:, :4], out_b[:, :4], rtol=0, atol=1e-5)


def test_gqa_attention_supports_grouped_kv_heads() -> None:
    attn = PlainGQAAttention(d_model=32, n_q_heads=4, n_kv_heads=2, head_dim=8)
    x = Tensor.randn(1, 3, 32, dtype=dtypes.float32)
    y = attn(x)
    assert y.shape == (1, 3, 32)


def test_conv_gated_gqa_preserves_shape() -> None:
    attn = ConvGatedGQAAttention(
        d_model=16,
        n_q_heads=4,
        n_kv_heads=1,
        head_dim=4,
        conv_block=2,
        conv_channels=2,
    )
    x = Tensor.randn(2, 5, 16, dtype=dtypes.float32)
    y = attn(x)
    assert y.shape == x.shape


def test_conv_gated_gqa_is_causal() -> None:
    Tensor.manual_seed(6)
    attn = ConvGatedGQAAttention(
        d_model=16,
        n_q_heads=4,
        n_kv_heads=1,
        head_dim=4,
        conv_block=2,
        conv_channels=2,
    )
    prefix = Tensor.randn(1, 4, 16, dtype=dtypes.float32)
    suffix_a = Tensor.randn(1, 1, 16, dtype=dtypes.float32)
    suffix_b = Tensor.randn(1, 1, 16, dtype=dtypes.float32)

    out_a = attn(prefix.cat(suffix_a, dim=1)).numpy()
    out_b = attn(prefix.cat(suffix_b, dim=1)).numpy()
    np.testing.assert_allclose(out_a[:, :4], out_b[:, :4], rtol=0, atol=1e-5)
