from __future__ import annotations

from dataclasses import dataclass

from tinygrad import Tensor, nn

from chimera.config import ModelConfig
from chimera.modules.attn_res import AttnResState
from chimera.modules.layer import ChimeraAttentionLayer, ChimeraMambaLayer
from chimera.modules.mamba3_siso import Mamba3SISOState


@dataclass
class ChimeraForwardOutput:
    logits: Tensor
    mixer_states: list[Mamba3SISOState]
    hidden: Tensor


class ChimeraModel:
    def __init__(self, config: ModelConfig) -> None:
        unsupported = sorted(set(config.layer_pattern) - {"mamba", "conv_attn"})
        if unsupported:
            raise NotImplementedError(
                f"unsupported layer kinds in current model stack: {', '.join(unsupported)}"
            )

        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.final_norm = nn.RMSNorm(config.d_model)
        self.layers = []
        for layer_kind in config.layer_pattern:
            if layer_kind == "mamba":
                layer = ChimeraMambaLayer(
                    d_model=config.d_model,
                    d_ff=config.ffn.hidden_dim,
                    d_state=config.mamba.state_dim,
                    expand=config.mamba.inner_dim // config.d_model,
                    headdim=config.d_model // config.mamba.n_heads,
                )
            else:
                layer = ChimeraAttentionLayer(
                    d_model=config.d_model,
                    d_ff=config.ffn.hidden_dim,
                    variant=config.conv_attn.variant,
                    n_q_heads=config.conv_attn.n_q_heads,
                    n_kv_heads=config.conv_attn.n_kv_heads,
                    head_dim=config.conv_attn.head_dim,
                    conv_block=config.conv_attn.conv_block,
                    conv_channels=config.conv_attn.conv_channels,
                )
            self.layers.append(layer)

    def __call__(
        self,
        tokens: Tensor,
        mixer_states: list[Mamba3SISOState | None] | None = None,
    ) -> ChimeraForwardOutput:
        x = self.embedding(tokens)
        depth_state = AttnResState.from_embedding(x)
        if mixer_states is None:
            mixer_states = [None] * len(self.layers)

        next_states: list[Mamba3SISOState] = []
        for idx, layer in enumerate(self.layers):
            at_boundary = (idx + 1) % self.config.attn_res.block_size_layers == 0
            layer_out = layer(depth_state, mixer_state=mixer_states[idx], commit_block=at_boundary)
            depth_state = layer_out.depth_state
            if not Tensor.training:
                depth_state.realize_()
            next_states.append(layer_out.mixer_state)

        final_hidden = (
            depth_state.partial_block
            if depth_state.partial_block is not None
            else depth_state.blocks[-1]
        )
        final_hidden = self.final_norm(final_hidden)
        logits = final_hidden @ self.embedding.weight.transpose()
        return ChimeraForwardOutput(logits=logits, mixer_states=next_states, hidden=final_hidden)

    def loss(
        self,
        tokens: Tensor,
        targets: Tensor,
        mixer_states: list[Mamba3SISOState | None] | None = None,
    ) -> tuple[Tensor, ChimeraForwardOutput]:
        output = self(tokens, mixer_states=mixer_states)
        loss = output.logits.sparse_categorical_crossentropy(targets)
        return loss, output
