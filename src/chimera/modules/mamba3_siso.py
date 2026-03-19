from __future__ import annotations

import math
from dataclasses import dataclass

from tinygrad import Tensor, dtypes


@dataclass
class Mamba3SISOState:
    angle_state: Tensor
    ssm_state: Tensor
    k_state: Tensor
    v_state: Tensor

    @classmethod
    def zeros(
        cls,
        batch: int,
        nheads: int,
        headdim_qk: int,
        headdim_v: int,
        angle_dim: int,
        dtype: dtypes.DType = dtypes.float32,
    ) -> Mamba3SISOState:
        return cls(
            angle_state=Tensor.zeros(batch, nheads, angle_dim, dtype=dtypes.float32),
            ssm_state=Tensor.zeros(batch, nheads, headdim_v, headdim_qk, dtype=dtypes.float32),
            k_state=Tensor.zeros(batch, nheads, headdim_qk, dtype=dtype),
            v_state=Tensor.zeros(batch, nheads, headdim_v, dtype=dtype),
        )


def _repeat_heads(tensor: Tensor, target_heads: int) -> Tensor:
    if tensor.shape[-2] == target_heads:
        return tensor
    assert target_heads % tensor.shape[-2] == 0
    repeats = target_heads // tensor.shape[-2]
    shape = tensor.shape
    return tensor.reshape(*shape[:-2], shape[-2], 1, shape[-1]).expand(
        *shape[:-2],
        shape[-2],
        repeats,
        shape[-1],
    ).reshape(*shape[:-2], target_heads, shape[-1])


def _apply_rotary(tensor: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    rotary_dim = cos.shape[-1] * 2
    tensor_rot = tensor[..., :rotary_dim]
    tensor_pass = tensor[..., rotary_dim:]
    pairs = tensor_rot.reshape(*tensor_rot.shape[:-1], cos.shape[-1], 2)
    x0 = pairs[..., 0]
    x1 = pairs[..., 1]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    rotated = Tensor.stack(y0, y1, dim=-1).reshape(*tensor_rot.shape)
    if tensor_pass.shape[-1] == 0:
        return rotated
    return rotated.cat(tensor_pass, dim=-1)


def mamba3_siso_step(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    adt: Tensor,
    dt: Tensor,
    trap: Tensor,
    q_bias: Tensor,
    k_bias: Tensor,
    angles: Tensor,
    state: Mamba3SISOState | None = None,
    d: Tensor | None = None,
    z: Tensor | None = None,
    wrap_angles: bool = True,
) -> tuple[Tensor, Mamba3SISOState]:
    nheads = v.shape[-2]
    q = _repeat_heads(q, nheads) + _repeat_heads(q_bias, nheads).unsqueeze(0)
    k = _repeat_heads(k, nheads) + _repeat_heads(k_bias, nheads).unsqueeze(0)

    if state is None:
        state = Mamba3SISOState.zeros(
            batch=q.shape[0],
            nheads=nheads,
            headdim_qk=q.shape[-1],
            headdim_v=v.shape[-1],
            angle_dim=angles.shape[-1],
            dtype=q.dtype,
        )

    two_pi = 2.0 * math.pi
    angle_delta = angles.tanh().cast(dtypes.float32) * math.pi
    angle_state = state.angle_state + angle_delta * dt.unsqueeze(-1).cast(dtypes.float32)
    if wrap_angles:
        angle_state = angle_state - two_pi * (angle_state / two_pi).floor()

    cos_angles = angle_state.cos()
    sin_angles = angle_state.sin()
    q_rot = _apply_rotary(q, cos_angles, sin_angles)
    k_rot = _apply_rotary(k, cos_angles, sin_angles)

    trap = trap.sigmoid().cast(dtypes.float32)
    alpha = adt.cast(dtypes.float32).exp()
    beta = (1.0 - trap) * dt.cast(dtypes.float32) * alpha
    gamma = trap * dt.cast(dtypes.float32)

    prev_outer = (
        state.v_state.unsqueeze(-1).cast(dtypes.float32)
        * state.k_state.unsqueeze(-2).cast(dtypes.float32)
    )
    curr_outer = v.unsqueeze(-1).cast(dtypes.float32) * k_rot.unsqueeze(-2).cast(dtypes.float32)
    ssm_state = alpha.unsqueeze(-1).unsqueeze(-1) * state.ssm_state
    ssm_state = ssm_state + beta.unsqueeze(-1).unsqueeze(-1) * prev_outer
    ssm_state = ssm_state + gamma.unsqueeze(-1).unsqueeze(-1) * curr_outer

    out = (ssm_state * q_rot.unsqueeze(-2).cast(dtypes.float32)).sum(axis=-1)
    if d is not None:
        out = out + d.cast(dtypes.float32).unsqueeze(0).unsqueeze(-1) * v.cast(dtypes.float32)
    if z is not None:
        out = out * z.cast(dtypes.float32) * z.sigmoid().cast(dtypes.float32)

    next_state = Mamba3SISOState(
        angle_state=angle_state,
        ssm_state=ssm_state,
        k_state=k_rot,
        v_state=v,
    )
    return out, next_state


def mamba3_siso_scan(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    adt: Tensor,
    dt: Tensor,
    trap: Tensor,
    q_bias: Tensor,
    k_bias: Tensor,
    angles: Tensor,
    state: Mamba3SISOState | None = None,
    d: Tensor | None = None,
    z: Tensor | None = None,
    wrap_angles: bool = True,
) -> tuple[Tensor, Mamba3SISOState]:
    outputs: list[Tensor] = []
    next_state = state
    for idx in range(q.shape[1]):
        z_t = z[:, idx] if z is not None else None
        out, next_state = mamba3_siso_step(
            q=q[:, idx],
            k=k[:, idx],
            v=v[:, idx],
            adt=adt[:, :, idx],
            dt=dt[:, :, idx],
            trap=trap[:, :, idx],
            q_bias=q_bias,
            k_bias=k_bias,
            angles=angles[:, idx],
            state=next_state,
            d=d,
            z=z_t,
            wrap_angles=wrap_angles,
        )
        outputs.append(out)
    assert next_state is not None
    return Tensor.stack(*outputs, dim=1), next_state
