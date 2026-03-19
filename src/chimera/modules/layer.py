from __future__ import annotations

from dataclasses import dataclass

from tinygrad import Tensor, nn

from chimera.modules.attn_res import AttnResOutput, AttnResState, BlockAttnRes
from chimera.modules.gqa_attention import ConvGatedGQAAttention, PlainGQAAttention
from chimera.modules.mamba3_block import Mamba3SISOBlock
from chimera.modules.mamba3_siso import Mamba3SISOState


class ReLU2FFN:
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def __call__(self, x: Tensor) -> Tensor:
        hidden = self.up_proj(x)
        hidden = hidden.relu()
        return self.down_proj(hidden * hidden)


@dataclass
class ChimeraLayerOutput:
    depth_state: AttnResState
    mixer_state: Mamba3SISOState | None
    mixer_selection: AttnResOutput
    ffn_selection: AttnResOutput
    committed_block: Tensor | None


class ChimeraLayer:
    def __init__(
        self,
        mixer,
        d_model: int,
        d_ff: int,
    ) -> None:
        self.mixer_attn_res = BlockAttnRes(d_model)
        self.ffn_attn_res = BlockAttnRes(d_model)
        self.mixer_norm = nn.RMSNorm(d_model)
        self.ffn_norm = nn.RMSNorm(d_model)
        self.mixer = mixer
        self.ffn = ReLU2FFN(d_model=d_model, hidden_dim=d_ff)

    def __call__(
        self,
        depth_state: AttnResState,
        mixer_state: Mamba3SISOState | None = None,
        commit_block: bool = False,
    ) -> ChimeraLayerOutput:
        mixer_selection = self.mixer_attn_res(depth_state.blocks, depth_state.partial_block)
        mixer_input = self.mixer_norm(mixer_selection.mixed)
        if mixer_state is None:
            mixer_result = self.mixer(mixer_input)
        else:
            mixer_result = self.mixer(mixer_input, state=mixer_state)

        if isinstance(mixer_result, tuple):
            mixer_out, next_mixer_state = mixer_result
        else:
            mixer_out, next_mixer_state = mixer_result, None
        depth_state.accumulate(mixer_out)

        ffn_selection = self.ffn_attn_res(depth_state.blocks, depth_state.partial_block)
        ffn_input = self.ffn_norm(ffn_selection.mixed)
        ffn_out = self.ffn(ffn_input)
        depth_state.accumulate(ffn_out)

        committed_block = depth_state.finalize_block() if commit_block else None
        return ChimeraLayerOutput(
            depth_state=depth_state,
            mixer_state=next_mixer_state,
            mixer_selection=mixer_selection,
            ffn_selection=ffn_selection,
            committed_block=committed_block,
        )


class ChimeraMambaLayer(ChimeraLayer):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        d_state: int,
        expand: int = 2,
        headdim: int = 64,
        bc_heads: int = 1,
    ) -> None:
        mixer = Mamba3SISOBlock(
            d_model=d_model,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            bc_heads=bc_heads,
        )
        super().__init__(mixer=mixer, d_model=d_model, d_ff=d_ff)


class ChimeraAttentionLayer(ChimeraLayer):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        variant: str = "gqa",
        conv_block: int = 8,
        conv_channels: int = 4,
    ) -> None:
        if variant == "gqa":
            mixer = PlainGQAAttention(
                d_model=d_model,
                n_q_heads=n_q_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
            )
        elif variant == "conv_gated_gqa":
            mixer = ConvGatedGQAAttention(
                d_model=d_model,
                n_q_heads=n_q_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                conv_block=conv_block,
                conv_channels=conv_channels,
            )
        else:
            raise NotImplementedError(f"unknown attention variant: {variant}")
        super().__init__(mixer=mixer, d_model=d_model, d_ff=d_ff)
