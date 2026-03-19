from __future__ import annotations

import math

import numpy as np
from tinygrad import Tensor, dtypes

from chimera.modules.mamba3_siso import Mamba3SISOState, mamba3_siso_scan, mamba3_siso_step


def numpy_mamba3_step(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    adt: np.ndarray,
    dt: np.ndarray,
    trap: np.ndarray,
    q_bias: np.ndarray,
    k_bias: np.ndarray,
    angles: np.ndarray,
    angle_state: np.ndarray,
    ssm_state: np.ndarray,
    k_state: np.ndarray,
    v_state: np.ndarray,
    d: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    def repeat_heads(x: np.ndarray, target_heads: int) -> np.ndarray:
        if x.shape[-2] == target_heads:
            return x
        repeats = target_heads // x.shape[-2]
        return np.repeat(x, repeats, axis=-2)

    def apply_rotary(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        rotary_dim = cos.shape[-1] * 2
        x_rot = x[..., :rotary_dim]
        x_pass = x[..., rotary_dim:]
        pairs = x_rot.reshape(*x_rot.shape[:-1], cos.shape[-1], 2)
        y0 = pairs[..., 0] * cos - pairs[..., 1] * sin
        y1 = pairs[..., 0] * sin + pairs[..., 1] * cos
        rotated = np.stack([y0, y1], axis=-1).reshape(*x_rot.shape)
        if x_pass.shape[-1] == 0:
            return rotated
        return np.concatenate([rotated, x_pass], axis=-1)

    nheads = v.shape[-2]
    q = repeat_heads(q, nheads) + repeat_heads(q_bias, nheads)[None]
    k = repeat_heads(k, nheads) + repeat_heads(k_bias, nheads)[None]

    angle_state = angle_state + np.tanh(angles) * math.pi * dt[..., None]
    angle_state = angle_state - (2.0 * math.pi) * np.floor(angle_state / (2.0 * math.pi))
    q_rot = apply_rotary(q, np.cos(angle_state), np.sin(angle_state))
    k_rot = apply_rotary(k, np.cos(angle_state), np.sin(angle_state))

    trap = 1.0 / (1.0 + np.exp(-trap))
    alpha = np.exp(adt)
    beta = (1.0 - trap) * dt * alpha
    gamma = trap * dt

    prev_outer = v_state[..., :, None] * k_state[..., None, :]
    curr_outer = v[..., :, None] * k_rot[..., None, :]
    ssm_state = alpha[..., None, None] * ssm_state
    ssm_state = ssm_state + beta[..., None, None] * prev_outer
    ssm_state = ssm_state + gamma[..., None, None] * curr_outer
    out = (ssm_state * q_rot[..., None, :]).sum(axis=-1)

    if d is not None:
        out = out + d[None, :, None] * v
    if z is not None:
        out = out * z * (1.0 / (1.0 + np.exp(-z)))
    return out, (angle_state, ssm_state, k_rot, v)


def test_mamba3_siso_step_matches_numpy_reference() -> None:
    q = np.array([[[0.2, -0.1, 0.3, 0.4]]], dtype=np.float32)
    k = np.array([[[0.5, 0.2, -0.3, 0.1]]], dtype=np.float32)
    v = np.array([[[0.7, -0.4, 0.2]]], dtype=np.float32)
    adt = np.array([[[-0.2]]], dtype=np.float32)
    dt = np.array([[[0.3]]], dtype=np.float32)
    trap = np.array([[[0.1]]], dtype=np.float32)
    q_bias = np.array([[0.0, 0.1, 0.0, -0.1]], dtype=np.float32)
    k_bias = np.array([[0.05, 0.0, -0.05, 0.0]], dtype=np.float32)
    angles = np.array([[[0.2, -0.3]]], dtype=np.float32)
    d = np.array([0.25], dtype=np.float32)
    z = np.array([[[0.1, -0.2, 0.3]]], dtype=np.float32)

    out, state = mamba3_siso_step(
        q=Tensor(q, dtype=dtypes.float32),
        k=Tensor(k, dtype=dtypes.float32),
        v=Tensor(v, dtype=dtypes.float32),
        adt=Tensor(adt[:, :, 0], dtype=dtypes.float32),
        dt=Tensor(dt[:, :, 0], dtype=dtypes.float32),
        trap=Tensor(trap[:, :, 0], dtype=dtypes.float32),
        q_bias=Tensor(q_bias, dtype=dtypes.float32),
        k_bias=Tensor(k_bias, dtype=dtypes.float32),
        angles=Tensor(angles[:, 0], dtype=dtypes.float32),
        d=Tensor(d, dtype=dtypes.float32),
        z=Tensor(z[:, 0], dtype=dtypes.float32),
    )

    expected_out, expected_state = numpy_mamba3_step(
        q=q,
        k=k,
        v=v,
        adt=adt[:, :, 0],
        dt=dt[:, :, 0],
        trap=trap[:, :, 0],
        q_bias=q_bias,
        k_bias=k_bias,
        angles=angles[:, 0],
        angle_state=np.zeros((1, 1, 2), dtype=np.float32),
        ssm_state=np.zeros((1, 1, 3, 4), dtype=np.float32),
        k_state=np.zeros((1, 1, 4), dtype=np.float32),
        v_state=np.zeros((1, 1, 3), dtype=np.float32),
        d=d,
        z=z[:, 0],
    )

    np.testing.assert_allclose(out.numpy(), expected_out, rtol=0, atol=1e-6)
    np.testing.assert_allclose(state.angle_state.numpy(), expected_state[0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(state.ssm_state.numpy(), expected_state[1], rtol=0, atol=1e-6)


def test_mamba3_siso_scan_matches_chunked_execution() -> None:
    rng = np.random.default_rng(0)
    batch, seqlen, nheads, qdim, vdim, angle_dim = 2, 4, 2, 4, 3, 2
    q = rng.normal(size=(batch, seqlen, nheads, qdim)).astype(np.float32)
    k = rng.normal(size=(batch, seqlen, nheads, qdim)).astype(np.float32)
    v = rng.normal(size=(batch, seqlen, nheads, vdim)).astype(np.float32)
    adt = rng.normal(size=(batch, nheads, seqlen)).astype(np.float32) * 0.1
    dt = np.abs(rng.normal(size=(batch, nheads, seqlen)).astype(np.float32)) * 0.2 + 0.05
    trap = rng.normal(size=(batch, nheads, seqlen)).astype(np.float32)
    q_bias = rng.normal(size=(nheads, qdim)).astype(np.float32) * 0.1
    k_bias = rng.normal(size=(nheads, qdim)).astype(np.float32) * 0.1
    angles = rng.normal(size=(batch, seqlen, nheads, angle_dim)).astype(np.float32)
    d = rng.normal(size=(nheads,)).astype(np.float32) * 0.1

    full_out, full_state = mamba3_siso_scan(
        q=Tensor(q, dtype=dtypes.float32),
        k=Tensor(k, dtype=dtypes.float32),
        v=Tensor(v, dtype=dtypes.float32),
        adt=Tensor(adt, dtype=dtypes.float32),
        dt=Tensor(dt, dtype=dtypes.float32),
        trap=Tensor(trap, dtype=dtypes.float32),
        q_bias=Tensor(q_bias, dtype=dtypes.float32),
        k_bias=Tensor(k_bias, dtype=dtypes.float32),
        angles=Tensor(angles, dtype=dtypes.float32),
        d=Tensor(d, dtype=dtypes.float32),
    )

    first_out, carry_state = mamba3_siso_scan(
        q=Tensor(q[:, :2], dtype=dtypes.float32),
        k=Tensor(k[:, :2], dtype=dtypes.float32),
        v=Tensor(v[:, :2], dtype=dtypes.float32),
        adt=Tensor(adt[:, :, :2], dtype=dtypes.float32),
        dt=Tensor(dt[:, :, :2], dtype=dtypes.float32),
        trap=Tensor(trap[:, :, :2], dtype=dtypes.float32),
        q_bias=Tensor(q_bias, dtype=dtypes.float32),
        k_bias=Tensor(k_bias, dtype=dtypes.float32),
        angles=Tensor(angles[:, :2], dtype=dtypes.float32),
        d=Tensor(d, dtype=dtypes.float32),
    )
    second_out, second_state = mamba3_siso_scan(
        q=Tensor(q[:, 2:], dtype=dtypes.float32),
        k=Tensor(k[:, 2:], dtype=dtypes.float32),
        v=Tensor(v[:, 2:], dtype=dtypes.float32),
        adt=Tensor(adt[:, :, 2:], dtype=dtypes.float32),
        dt=Tensor(dt[:, :, 2:], dtype=dtypes.float32),
        trap=Tensor(trap[:, :, 2:], dtype=dtypes.float32),
        q_bias=Tensor(q_bias, dtype=dtypes.float32),
        k_bias=Tensor(k_bias, dtype=dtypes.float32),
        angles=Tensor(angles[:, 2:], dtype=dtypes.float32),
        state=carry_state,
        d=Tensor(d, dtype=dtypes.float32),
    )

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


def test_mamba3_siso_scan_accepts_expanded_head_groups() -> None:
    state = Mamba3SISOState.zeros(batch=1, nheads=2, headdim_qk=4, headdim_v=3, angle_dim=2)
    q = Tensor.ones(1, 1, 1, 4, dtype=dtypes.float32)
    k = Tensor.ones(1, 1, 1, 4, dtype=dtypes.float32)
    v = Tensor.ones(1, 1, 2, 3, dtype=dtypes.float32)
    out, next_state = mamba3_siso_scan(
        q=q,
        k=k,
        v=v,
        adt=Tensor.zeros(1, 2, 1, dtype=dtypes.float32),
        dt=Tensor.ones(1, 2, 1, dtype=dtypes.float32) * 0.1,
        trap=Tensor.zeros(1, 2, 1, dtype=dtypes.float32),
        q_bias=Tensor.zeros(1, 4, dtype=dtypes.float32),
        k_bias=Tensor.zeros(1, 4, dtype=dtypes.float32),
        angles=Tensor.zeros(1, 1, 2, 2, dtype=dtypes.float32),
        state=state,
    )
    assert out.shape == (1, 1, 2, 3)
    assert next_state.k_state.shape == (1, 2, 4)
