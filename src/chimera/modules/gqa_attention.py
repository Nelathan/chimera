from __future__ import annotations

from tinygrad import Tensor, dtypes, nn


class PlainGQAAttention:
    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
    ) -> None:
        assert d_model == n_q_heads * head_dim
        assert n_q_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim

        self.q_proj = nn.Linear(d_model, n_q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.out_proj = nn.Linear(n_q_heads * head_dim, d_model, bias=False)
        self.q_norm = nn.RMSNorm(head_dim)
        self.k_norm = nn.RMSNorm(head_dim)
        self.tau = Tensor.ones(n_q_heads, dtype=dtypes.float32)

    def project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(batch, seq_len, self.n_q_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch, seq_len, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch, seq_len, self.n_kv_heads, self.head_dim)
        q = self.q_norm(q) * self.tau.reshape(1, 1, self.n_q_heads, 1)
        k = self.k_norm(k)
        return q, k, v

    def attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return q.scaled_dot_product_attention(k, v, is_causal=True, enable_gqa=True)

    def __call__(self, x: Tensor) -> Tensor:
        batch, seq_len, _ = x.shape
        q, k, v = self.project(x)
        y = self.attend(q, k, v)
        y = y.reshape(batch, seq_len, self.d_model)
        return self.out_proj(y.cast(x.dtype))


class ConvGatedGQAAttention(PlainGQAAttention):
    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        conv_block: int,
        conv_channels: int,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_q_heads=n_q_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
        )
        self.conv_block = conv_block
        self.conv_channels = conv_channels
        self.gate_proj = nn.Linear(d_model, n_q_heads * conv_channels, bias=False)
        self.value_gate_proj = nn.Linear(d_model, n_kv_heads * conv_channels, bias=False)

    def _block_gate(self, x: Tensor) -> tuple[Tensor, Tensor]:
        batch, seq_len, _ = x.shape
        gate = self.gate_proj(x).reshape(batch, seq_len, self.n_q_heads, self.conv_channels)
        v_gate = self.value_gate_proj(x).reshape(
            batch,
            seq_len,
            self.n_kv_heads,
            self.conv_channels,
        )

        pad = (-seq_len) % self.conv_block
        if pad:
            gate = gate.pad(((0, 0), (0, pad), (0, 0), (0, 0)))
            v_gate = v_gate.pad(((0, 0), (0, pad), (0, 0), (0, 0)))

        n_blocks = (seq_len + pad) // self.conv_block
        gate = gate.reshape(
            batch,
            n_blocks,
            self.conv_block,
            self.n_q_heads,
            self.conv_channels,
        ).mean(axis=2)
        v_gate = v_gate.reshape(
            batch,
            n_blocks,
            self.conv_block,
            self.n_kv_heads,
            self.conv_channels,
        ).mean(axis=2)
        gate = gate.sigmoid().sum(axis=-1)
        v_gate = v_gate.sigmoid().sum(axis=-1)
        gate = gate[:, :n_blocks]
        v_gate = v_gate[:, :n_blocks]
        return gate, v_gate

    def __call__(self, x: Tensor) -> Tensor:
        batch, seq_len, _ = x.shape
        q, k, v = self.project(x)
        gate, v_gate = self._block_gate(x)

        q_bhtd = q.permute(0, 2, 1, 3)
        k_bhtd = k.permute(0, 2, 1, 3)
        v_bhtd = v.permute(0, 2, 1, 3)

        k_exp = k_bhtd.expand(batch, self.n_q_heads, seq_len, self.head_dim)
        v_exp = v_bhtd.expand(batch, self.n_q_heads, seq_len, self.head_dim)

        block_ids = Tensor.arange(seq_len, dtype=dtypes.int32) // self.conv_block
        gate_per_pos = gate.gather(
            1,
            block_ids.reshape(1, seq_len, 1).expand(batch, seq_len, self.n_q_heads),
        )
        gate_per_pos = gate_per_pos.permute(0, 2, 1).unsqueeze(-1)
        v_gate_per_pos = v_gate.gather(
            1,
            block_ids.reshape(1, seq_len, 1).expand(batch, seq_len, self.n_kv_heads),
        )
        v_gate_per_pos = v_gate_per_pos.permute(0, 2, 1).unsqueeze(-1)
        v_gate_per_pos = v_gate_per_pos.expand(batch, self.n_q_heads, seq_len, 1)

        k_mod = k_exp * (1.0 + gate_per_pos)
        v_mod = v_exp * (1.0 + v_gate_per_pos)
        y = q_bhtd.scaled_dot_product_attention(k_mod, v_mod, is_causal=True)
        y = y.permute(0, 2, 1, 3).reshape(batch, seq_len, self.d_model)
        return self.out_proj(y.cast(x.dtype))
