from __future__ import annotations

from dataclasses import dataclass

from tinygrad import Tensor, dtypes, nn


@dataclass
class AttnResOutput:
    mixed: Tensor
    weights: Tensor
    stacked_sources: Tensor


@dataclass
class AttnResState:
    blocks: list[Tensor]
    partial_block: Tensor | None = None

    @classmethod
    def from_embedding(cls, embedding: Tensor) -> AttnResState:
        return cls(blocks=[embedding], partial_block=None)

    def sources(self) -> list[Tensor]:
        if self.partial_block is None:
            return list(self.blocks)
        return [*self.blocks, self.partial_block]

    def accumulate(self, delta: Tensor) -> None:
        if self.partial_block is None:
            self.partial_block = delta
            return
        self.partial_block = self.partial_block + delta

    def finalize_block(self) -> Tensor:
        assert self.partial_block is not None
        completed = self.partial_block
        self.blocks.append(completed)
        self.partial_block = None
        return completed

    def realize_(self) -> None:
        self.blocks = [block.realize() for block in self.blocks]
        if self.partial_block is not None:
            self.partial_block = self.partial_block.realize()


def _stack_sources(blocks: list[Tensor], partial_block: Tensor | None) -> Tensor:
    sources = list(blocks)
    if partial_block is not None:
        sources.append(partial_block)
    return Tensor.stack(*sources)


def block_attn_res(
    blocks: list[Tensor],
    partial_block: Tensor | None,
    pseudo_query: Tensor,
    norm: nn.RMSNorm,
) -> AttnResOutput:
    """
    Depth-wise softmax routing from the AttnRes paper pseudocode.

    `blocks` are completed depth sources. `partial_block` is the current
    intra-block accumulation. The returned `mixed` tensor is the selected
    input for the next sublayer.
    """

    sources = _stack_sources(blocks, partial_block).cast(dtypes.float32)
    keys = norm(sources)
    logits = (keys * pseudo_query.reshape(1, 1, 1, -1)).sum(axis=-1)
    weights = logits.softmax(axis=0)
    mixed = (weights.unsqueeze(-1) * sources).sum(axis=0)
    return AttnResOutput(mixed=mixed, weights=weights, stacked_sources=sources)


class BlockAttnRes:
    def __init__(self, d_model: int) -> None:
        self.norm = nn.RMSNorm(d_model)
        self.pseudo_query = Tensor.zeros(d_model, dtype=dtypes.float32)

    def __call__(self, blocks: list[Tensor], partial_block: Tensor | None) -> AttnResOutput:
        return block_attn_res(
            blocks=blocks,
            partial_block=partial_block,
            pseudo_query=self.pseudo_query,
            norm=self.norm,
        )
