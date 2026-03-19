from __future__ import annotations

import numpy as np
from tinygrad import Tensor, dtypes

from chimera.modules.mamba3_block import Mamba3SISOBlock


def test_mamba3_block_forward_shapes_match_input() -> None:
    block = Mamba3SISOBlock(d_model=16, d_state=8, expand=2, headdim=4)
    x = Tensor.randn(2, 5, 16, dtype=dtypes.float32)
    out, state = block(x)
    assert out.shape == x.shape
    assert state.angle_state.shape == (2, 8, 2)
    assert state.ssm_state.shape == (2, 8, 4, 8)


def test_mamba3_block_chunked_forward_matches_full_forward() -> None:
    Tensor.manual_seed(7)
    block = Mamba3SISOBlock(d_model=16, d_state=8, expand=2, headdim=4)
    x = Tensor.randn(2, 6, 16, dtype=dtypes.float32)

    full_out, full_state = block(x)
    first_out, carry = block(x[:, :3])
    second_out, second_state = block(x[:, 3:], state=carry)

    chunked = np.concatenate([first_out.numpy(), second_out.numpy()], axis=1)
    np.testing.assert_allclose(full_out.numpy(), chunked, rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        full_state.angle_state.numpy(),
        second_state.angle_state.numpy(),
        rtol=0,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        full_state.ssm_state.numpy(),
        second_state.ssm_state.numpy(),
        rtol=0,
        atol=1e-5,
    )


def test_mamba3_block_accepts_external_initial_state() -> None:
    block = Mamba3SISOBlock(d_model=16, d_state=8, expand=2, headdim=4)
    state = block.initial_state(batch_size=3)
    x = Tensor.zeros(3, 2, 16, dtype=dtypes.float32)
    out, next_state = block(x, state=state)
    assert out.shape == (3, 2, 16)
    assert next_state.k_state.shape == (3, 8, 8)
