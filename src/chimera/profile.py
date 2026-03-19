from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from tinygrad import Tensor, nn

from chimera.config import ModelConfig, with_vocab_size
from chimera.data import (
    TINYSTORIES_DATASET_ROOT,
    TINYSTORIES_TOKEN_STREAM_ROOT,
    TINYSTORIES_TOKENIZER_ROOT,
    ensure_tinystories_dataset,
    ensure_tinystories_token_stream,
    ensure_tinystories_tokenizer,
    load_tinystories_token_stream,
)
from chimera.data.batching import build_next_token_batch
from chimera.model import ChimeraModel
from chimera.modules.attn_res import AttnResState
from chimera.train import build_optimizer


@dataclass(frozen=True)
class LayerProfile:
    name: str
    kind: str
    seconds: float


@dataclass(frozen=True)
class ForwardProfile:
    entries: list[LayerProfile]
    total_seconds: float


@dataclass(frozen=True)
class TrainStepProfile:
    loss: float
    forward_seconds: float
    loss_seconds: float
    backward_seconds: float
    optimizer_seconds: float
    total_seconds: float


@dataclass(frozen=True)
class TinyStoriesProfileReport:
    model_config: ModelConfig
    dataset_root: str
    train_split: str
    tokenizer_vocab_size: int
    tokenizer_dir: str
    tokenizer_created: bool
    train_document_count: int | None
    train_token_count: int
    batch_size: int
    seq_len: int
    forward_profile: ForwardProfile
    train_step_profile: TrainStepProfile


def profile_model_forward(
    model: ChimeraModel,
    tokens: Tensor,
) -> ForwardProfile:
    prev_training = Tensor.training
    Tensor.training = False
    try:
        entries: list[LayerProfile] = []
        total_started = perf_counter()

        started = perf_counter()
        embedding = model.embedding(tokens).realize()
        entries.append(
            LayerProfile(name="embedding", kind="embedding", seconds=perf_counter() - started)
        )

        depth_state = AttnResState.from_embedding(embedding)
        for idx, (layer_kind, layer) in enumerate(zip(model.config.layer_pattern, model.layers)):
            started = perf_counter()
            at_boundary = (idx + 1) % model.config.attn_res.block_size_layers == 0
            layer_out = layer(depth_state, commit_block=at_boundary)
            depth_state = layer_out.depth_state
            depth_state.realize_()
            entries.append(
                LayerProfile(
                    name=f"layer_{idx:02d}",
                    kind=layer_kind,
                    seconds=perf_counter() - started,
                )
            )

        final_hidden = (
            depth_state.partial_block
            if depth_state.partial_block is not None
            else depth_state.blocks[-1]
        )
        started = perf_counter()
        final_hidden = model.final_norm(final_hidden).realize()
        entries.append(
            LayerProfile(name="final_norm", kind="final_norm", seconds=perf_counter() - started)
        )

        started = perf_counter()
        (final_hidden @ model.embedding.weight.transpose()).realize()
        entries.append(
            LayerProfile(name="lm_head", kind="lm_head", seconds=perf_counter() - started)
        )
        return ForwardProfile(entries=entries, total_seconds=perf_counter() - total_started)
    finally:
        Tensor.training = prev_training


def profile_train_step(
    model: ChimeraModel,
    tokens: Tensor,
    targets: Tensor,
    *,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
) -> TrainStepProfile:
    forward_probe = ChimeraModel(model.config)
    prev_training = Tensor.training
    Tensor.training = True
    try:
        started = perf_counter()
        probe_output = forward_probe(tokens)
        probe_output.logits.realize()
        forward_seconds = perf_counter() - started
    finally:
        Tensor.training = prev_training

    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    params = nn.state.get_parameters(model)

    prev_training = Tensor.training
    Tensor.training = True
    try:
        optimizer.zero_grad()

        total_started = perf_counter()

        started = perf_counter()
        loss, _ = model.loss(tokens, targets)
        loss_value = float(loss.numpy())
        forward_and_loss_seconds = perf_counter() - started
        loss_seconds = max(0.0, forward_and_loss_seconds - forward_seconds)

        started = perf_counter()
        loss.backward()
        grads = [param.grad for param in params if param.grad is not None]
        for grad in grads:
            grad.realize()
        backward_seconds = perf_counter() - started

        started = perf_counter()
        optimizer.step()
        optimizer_seconds = perf_counter() - started

        return TrainStepProfile(
            loss=loss_value,
            forward_seconds=forward_seconds,
            loss_seconds=loss_seconds,
            backward_seconds=backward_seconds,
            optimizer_seconds=optimizer_seconds,
            total_seconds=perf_counter() - total_started,
        )
    finally:
        Tensor.training = prev_training


def profile_tinystories_step(
    config: ModelConfig,
    *,
    batch_size: int,
    seq_len: int,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    tokenizer_vocab_size: int | None = None,
    dataset_root: str | Path = TINYSTORIES_DATASET_ROOT,
    tokenizer_root: str | Path = TINYSTORIES_TOKENIZER_ROOT,
    token_stream_root: str | Path = TINYSTORIES_TOKEN_STREAM_ROOT,
    train_split: str = "train",
    max_tokenizer_docs: int | None = None,
    max_train_docs: int | None = None,
) -> TinyStoriesProfileReport:
    dataset_dir = ensure_tinystories_dataset(cache_root=dataset_root)
    target_vocab_size = config.vocab_size if tokenizer_vocab_size is None else tokenizer_vocab_size
    tokenizer_artifact = ensure_tinystories_tokenizer(
        target_vocab_size,
        dataset_root=dataset_dir,
        tokenizer_root=tokenizer_root,
        split=train_split,
        max_docs=max_tokenizer_docs,
    )
    ensure_tinystories_token_stream(
        train_split,
        vocab_size=target_vocab_size,
        dataset_root=dataset_dir,
        tokenizer_root=tokenizer_root,
        token_stream_root=token_stream_root,
        max_tokenizer_docs=max_tokenizer_docs,
        max_docs=max_train_docs,
    )
    tokenizer_vocab_size = tokenizer_artifact.tokenizer.get_vocab_size()
    train_stream = load_tinystories_token_stream(
        train_split,
        vocab_size=tokenizer_vocab_size,
        token_stream_root=token_stream_root,
        max_docs=max_train_docs,
    )
    assert len(train_stream) > batch_size * seq_len + 1

    tokens, targets = build_next_token_batch(train_stream, batch_size, seq_len, offset=0)
    model_config = with_vocab_size(config, tokenizer_vocab_size)

    forward_model = ChimeraModel(model_config)
    train_model = ChimeraModel(model_config)
    forward_profile = profile_model_forward(forward_model, tokens)
    train_step_profile = profile_train_step(
        train_model,
        tokens,
        targets,
        lr=lr,
        weight_decay=weight_decay,
    )

    return TinyStoriesProfileReport(
        model_config=model_config,
        dataset_root=str(dataset_dir),
        train_split=train_split,
        tokenizer_vocab_size=tokenizer_vocab_size,
        tokenizer_dir=str(tokenizer_artifact.directory),
        tokenizer_created=tokenizer_artifact.created,
        train_document_count=max_train_docs,
        train_token_count=len(train_stream),
        batch_size=batch_size,
        seq_len=seq_len,
        forward_profile=forward_profile,
        train_step_profile=train_step_profile,
    )
