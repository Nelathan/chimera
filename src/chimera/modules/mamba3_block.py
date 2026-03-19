from __future__ import annotations

import math

from tinygrad import Tensor, dtypes, nn

from chimera.modules.mamba3_siso import Mamba3SISOState, mamba3_siso_scan


class Mamba3SISOBlock:
    def __init__(
        self,
        d_model: int,
        d_state: int,
        expand: int = 2,
        headdim: int = 64,
        bc_heads: int = 1,
        rope_fraction: float = 0.5,
        a_floor: float = 1e-4,
    ) -> None:
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.headdim = headdim
        self.bc_heads = bc_heads
        self.a_floor = a_floor

        self.d_inner = self.expand * self.d_model
        assert self.d_inner % self.headdim == 0
        self.nheads = self.d_inner // self.headdim

        assert rope_fraction in (0.5, 1.0)
        split_tensor_size = int(d_state * rope_fraction)
        if split_tensor_size % 2 != 0:
            split_tensor_size -= 1
        self.num_rope_angles = split_tensor_size // 2
        assert self.num_rope_angles > 0

        d_in_proj = (
            2 * self.d_inner
            + 2 * self.d_state * self.bc_heads
            + 3 * self.nheads
            + self.num_rope_angles
        )
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=False)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        self.b_norm = nn.RMSNorm(self.d_state)
        self.c_norm = nn.RMSNorm(self.d_state)

        dt_min, dt_max, dt_init_floor = 1e-3, 1e-1, 1e-4
        dt = (
            Tensor.rand(self.nheads, dtype=dtypes.float32)
            * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).exp().clip(dt_init_floor)
        self.dt_bias = dt + (1.0 - (-dt).exp()).log()

        self.b_bias = Tensor.ones(self.nheads, self.d_state, dtype=dtypes.float32)
        self.c_bias = Tensor.ones(self.nheads, self.d_state, dtype=dtypes.float32)
        self.d = Tensor.ones(self.nheads, dtype=dtypes.float32)

    def initial_state(
        self,
        batch_size: int,
        dtype: dtypes.DType = dtypes.float32,
    ) -> Mamba3SISOState:
        return Mamba3SISOState.zeros(
            batch=batch_size,
            nheads=self.nheads,
            headdim_qk=self.d_state,
            headdim_v=self.headdim,
            angle_dim=self.num_rope_angles,
            dtype=dtype,
        )

    def _preprocess(self, u: Tensor) -> tuple[Tensor, ...]:
        proj = self.in_proj(u)
        sizes = [
            self.d_inner,
            self.d_inner,
            self.d_state * self.bc_heads,
            self.d_state * self.bc_heads,
            self.nheads,
            self.nheads,
            self.nheads,
            self.num_rope_angles,
        ]
        z, x, b, c, dd_dt, dd_a, trap, angles = proj.split(sizes, dim=-1)

        z = z.reshape(u.shape[0], u.shape[1], self.nheads, self.headdim)
        x = x.reshape(u.shape[0], u.shape[1], self.nheads, self.headdim)
        b = self.b_norm(b.reshape(u.shape[0], u.shape[1], self.bc_heads, self.d_state))
        c = self.c_norm(c.reshape(u.shape[0], u.shape[1], self.bc_heads, self.d_state))

        a = -dd_a.cast(dtypes.float32).softplus()
        a = a.clip(max_=-self.a_floor)
        dt = (dd_dt.cast(dtypes.float32) + self.dt_bias.reshape(1, 1, -1)).softplus()

        adt = (a * dt).permute(0, 2, 1)
        dt = dt.permute(0, 2, 1)
        trap = trap.permute(0, 2, 1)
        angles = angles.unsqueeze(-2).expand(
            u.shape[0],
            u.shape[1],
            self.nheads,
            self.num_rope_angles,
        )
        return c, b, x, adt, dt, trap, z, angles

    def __call__(
        self,
        u: Tensor,
        state: Mamba3SISOState | None = None,
    ) -> tuple[Tensor, Mamba3SISOState]:
        q, k, v, adt, dt, trap, z, angles = self._preprocess(u)
        y, next_state = mamba3_siso_scan(
            q=q,
            k=k,
            v=v,
            adt=adt,
            dt=dt,
            trap=trap,
            q_bias=self.c_bias,
            k_bias=self.b_bias,
            angles=angles,
            state=state,
            d=self.d,
            z=z,
            wrap_angles=False,
        )
        out = self.out_proj(y.reshape(u.shape[0], u.shape[1], self.d_inner).cast(u.dtype))
        return out, next_state
