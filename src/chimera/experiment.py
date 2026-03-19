from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from chimera.config import ModelConfig, with_vocab_size
from chimera.data import (
    LOCAL_TEXT_TOKENIZER_ROOT,
    TINYSTORIES_DATASET_ROOT,
    TINYSTORIES_TOKEN_STREAM_ROOT,
    TINYSTORIES_TOKENIZER_ROOT,
    encode_documents,
    ensure_tinystories_dataset,
    ensure_tinystories_token_stream,
    ensure_tinystories_tokenizer,
    ensure_tokenizer_for_vocab,
    load_tinystories_token_stream,
)
from chimera.data.batching import flatten_tokenized_documents
from chimera.loop import (
    EvalSnapshot,
    LocalEvalMetrics,
    WarmupStableDecaySchedule,
    evaluate_local_ce,
    run_local_training_loop,
    run_local_training_loop_with_eval,
)
from chimera.model import ChimeraModel
from chimera.telemetry import NullTracker, TrackerSettings, create_tracker


@dataclass(frozen=True)
class LocalTextRunReport:
    model_config: ModelConfig
    tokenizer_vocab_size: int
    tokenizer_dir: str
    tokenizer_created: bool
    train_losses: list[float]
    eval_before: LocalEvalMetrics
    eval_after: LocalEvalMetrics
    token_count: int
    document_count: int


@dataclass(frozen=True)
class TinyStoriesRunReport:
    model_config: ModelConfig
    dataset_root: str
    train_split: str
    eval_split: str
    tokenizer_vocab_size: int
    tokenizer_dir: str
    tokenizer_created: bool
    train_losses: list[float]
    periodic_evals: list[EvalSnapshot]
    eval_before: LocalEvalMetrics
    eval_after: LocalEvalMetrics
    train_token_count: int
    eval_token_count: int
    train_document_count: int | None
    eval_document_count: int | None
    setup_seconds: float
    train_seconds: float
    eval_before_seconds: float
    periodic_eval_seconds: float
    eval_after_seconds: float
    total_seconds: float


@dataclass(frozen=True)
class StreamRunResult:
    train_losses: list[float]
    eval_before: LocalEvalMetrics
    eval_after: LocalEvalMetrics
    eval_before_seconds: float
    train_seconds: float
    eval_after_seconds: float


def _build_tracker(
    tracker_settings: TrackerSettings | None,
    *,
    config: ModelConfig,
):
    if tracker_settings is None:
        return NullTracker()
    return create_tracker(tracker_settings, config=config)


def _log_eval_metrics(tracker, prefix: str, metrics: LocalEvalMetrics) -> None:
    tracker.log(
        {
            f"{prefix}/loss": metrics.loss,
            f"{prefix}/perplexity": metrics.perplexity,
            f"{prefix}/bpb": metrics.bpb,
            f"{prefix}/batches": metrics.batches,
        }
    )


def _run_stream_experiment(
    model_config: ModelConfig,
    train_stream,
    eval_stream,
    *,
    batch_size: int,
    seq_len: int,
    steps: int,
    lr: float,
    weight_decay: float,
    eval_batches: int,
    tracker_settings: TrackerSettings | None,
) -> StreamRunResult:
    tracker = _build_tracker(tracker_settings, config=model_config)
    try:
        model = ChimeraModel(model_config)
        eval_before_started = perf_counter()
        eval_before = evaluate_local_ce(
            model,
            token_stream=eval_stream,
            batch_size=batch_size,
            seq_len=seq_len,
            max_batches=eval_batches,
        )
        eval_before_seconds = perf_counter() - eval_before_started
        _log_eval_metrics(tracker, "eval/before", eval_before)
        train_started = perf_counter()
        train_metrics = run_local_training_loop(
            model,
            token_stream=train_stream,
            batch_size=batch_size,
            seq_len=seq_len,
            steps=steps,
            lr=lr,
            weight_decay=weight_decay,
            on_step=lambda step, loss: tracker.log({"train/step": step, "train/loss": loss}),
        )
        train_seconds = perf_counter() - train_started
        eval_after_started = perf_counter()
        eval_after = evaluate_local_ce(
            model,
            token_stream=eval_stream,
            batch_size=batch_size,
            seq_len=seq_len,
            max_batches=eval_batches,
        )
        eval_after_seconds = perf_counter() - eval_after_started
        _log_eval_metrics(tracker, "eval/after", eval_after)
        return StreamRunResult(
            train_losses=train_metrics.losses,
            eval_before=eval_before,
            eval_after=eval_after,
            eval_before_seconds=eval_before_seconds,
            train_seconds=train_seconds,
            eval_after_seconds=eval_after_seconds,
        )
    finally:
        tracker.finish()


def run_local_text_experiment(
    texts: Sequence[str],
    config: ModelConfig,
    *,
    batch_size: int,
    seq_len: int,
    steps: int,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    eval_batches: int = 2,
    tokenizer_vocab_size: int | None = None,
    tokenizer_root_dir: str | Path | None = None,
    tracker_settings: TrackerSettings | None = None,
) -> LocalTextRunReport:
    clean_texts = [text for text in texts if text.strip()]
    assert clean_texts

    target_vocab_size = config.vocab_size if tokenizer_vocab_size is None else tokenizer_vocab_size
    tokenizer_artifact = ensure_tokenizer_for_vocab(
        clean_texts,
        vocab_size=target_vocab_size,
        root_dir=LOCAL_TEXT_TOKENIZER_ROOT if tokenizer_root_dir is None else tokenizer_root_dir,
    )
    tokenizer = tokenizer_artifact.tokenizer
    tokenized = encode_documents(tokenizer, clean_texts)
    stream = flatten_tokenized_documents(tokenized)

    model_config = with_vocab_size(config, tokenizer.get_vocab_size())
    run = _run_stream_experiment(
        model_config,
        train_stream=stream,
        eval_stream=stream,
        batch_size=batch_size,
        seq_len=seq_len,
        steps=steps,
        lr=lr,
        weight_decay=weight_decay,
        eval_batches=eval_batches,
        tracker_settings=tracker_settings,
    )
    return LocalTextRunReport(
        model_config=model_config,
        tokenizer_vocab_size=tokenizer.get_vocab_size(),
        tokenizer_dir=str(tokenizer_artifact.directory),
        tokenizer_created=tokenizer_artifact.created,
        train_losses=run.train_losses,
        eval_before=run.eval_before,
        eval_after=run.eval_after,
        token_count=len(stream),
        document_count=len(clean_texts),
    )


def run_tinystories_experiment(
    config: ModelConfig,
    *,
    batch_size: int,
    seq_len: int,
    steps: int,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    eval_batches: int = 2,
    tokenizer_vocab_size: int | None = None,
    dataset_root: str | Path = TINYSTORIES_DATASET_ROOT,
    tokenizer_root: str | Path = TINYSTORIES_TOKENIZER_ROOT,
    token_stream_root: str | Path = TINYSTORIES_TOKEN_STREAM_ROOT,
    train_split: str = "train",
    eval_split: str = "val",
    max_tokenizer_docs: int | None = None,
    max_train_docs: int | None = None,
    max_eval_docs: int | None = None,
    eval_every: int = 0,
    warmup_steps: int = 0,
    stable_steps: int = 0,
    decay_steps: int = 0,
    min_lr_scale: float = 0.0,
    tracker_settings: TrackerSettings | None = None,
    log_every: int = 0,
) -> TinyStoriesRunReport:
    run_started = perf_counter()
    setup_started = perf_counter()
    dataset_dir = ensure_tinystories_dataset(cache_root=dataset_root)
    target_vocab_size = config.vocab_size if tokenizer_vocab_size is None else tokenizer_vocab_size
    tokenizer_artifact = ensure_tinystories_tokenizer(
        target_vocab_size,
        dataset_root=dataset_dir,
        tokenizer_root=tokenizer_root,
        split=train_split,
        max_docs=max_tokenizer_docs,
    )
    tokenizer = tokenizer_artifact.tokenizer

    tokenizer_vocab_size = tokenizer.get_vocab_size()
    ensure_tinystories_token_stream(
        train_split,
        vocab_size=target_vocab_size,
        dataset_root=dataset_dir,
        tokenizer_root=tokenizer_root,
        token_stream_root=token_stream_root,
        max_tokenizer_docs=max_tokenizer_docs,
        max_docs=max_train_docs,
    )
    ensure_tinystories_token_stream(
        eval_split,
        vocab_size=target_vocab_size,
        dataset_root=dataset_dir,
        tokenizer_root=tokenizer_root,
        token_stream_root=token_stream_root,
        max_tokenizer_docs=max_tokenizer_docs,
        max_docs=max_eval_docs,
    )
    train_stream = load_tinystories_token_stream(
        train_split,
        vocab_size=tokenizer_vocab_size,
        token_stream_root=token_stream_root,
        max_docs=max_train_docs,
    )
    eval_stream = load_tinystories_token_stream(
        eval_split,
        vocab_size=tokenizer_vocab_size,
        token_stream_root=token_stream_root,
        max_docs=max_eval_docs,
    )
    assert len(train_stream) > batch_size * seq_len + 1
    assert len(eval_stream) > batch_size * seq_len + 1
    setup_seconds = perf_counter() - setup_started

    model_config = with_vocab_size(config, tokenizer_vocab_size)
    eval_before_seconds = 0.0
    periodic_eval_seconds = 0.0
    eval_after_seconds = 0.0
    train_seconds = 0.0
    if eval_every > 0 or warmup_steps > 0 or stable_steps > 0 or decay_steps > 0:
        tracker = _build_tracker(tracker_settings, config=model_config)
        try:
            model = ChimeraModel(model_config)
            eval_before_started = perf_counter()
            eval_before = evaluate_local_ce(
                model,
                token_stream=eval_stream,
                batch_size=batch_size,
                seq_len=seq_len,
                max_batches=eval_batches,
            )
            eval_before_seconds = perf_counter() - eval_before_started
            _log_eval_metrics(tracker, "eval/before", eval_before)
            schedule = WarmupStableDecaySchedule(
                warmup_steps=warmup_steps,
                stable_steps=stable_steps,
                decay_steps=decay_steps,
                min_lr_scale=min_lr_scale,
            )
            train_started = perf_counter()

            def _on_step(step: int, loss: float) -> None:
                tracker.log({"train/step": step, "train/loss": loss})
                should_log = (
                    log_every > 0
                    and ((step + 1) % log_every == 0 or step == 0 or step == steps - 1)
                )
                if should_log:
                    print(f"step={step + 1}/{steps} train_loss={loss:.6f}", flush=True)

            def _on_eval(step: int, metrics: LocalEvalMetrics) -> None:
                nonlocal periodic_eval_seconds
                tracker.log(
                    {
                        "eval/step": step,
                        "eval/loss": metrics.loss,
                        "eval/perplexity": metrics.perplexity,
                        "eval/bpb": metrics.bpb,
                    }
                )
                if log_every > 0:
                    print(
                        (
                            f"eval_step={step + 1}/{steps} "
                            f"loss={metrics.loss:.6f} "
                            f"ppl={metrics.perplexity:.2f} "
                            f"bpb={metrics.bpb:.6f}"
                        ),
                        flush=True,
                    )

            train_metrics = run_local_training_loop_with_eval(
                model,
                train_stream,
                eval_stream,
                batch_size=batch_size,
                seq_len=seq_len,
                steps=steps,
                lr=lr,
                weight_decay=weight_decay,
                eval_every=eval_every,
                eval_batches=eval_batches,
                schedule=schedule if schedule.total_steps > 0 else None,
                on_step=_on_step,
                on_eval=_on_eval,
            )
            periodic_eval_seconds = train_metrics.eval_seconds
            train_seconds = perf_counter() - train_started - periodic_eval_seconds
            eval_after_started = perf_counter()
            eval_after = evaluate_local_ce(
                model,
                token_stream=eval_stream,
                batch_size=batch_size,
                seq_len=seq_len,
                max_batches=eval_batches,
            )
            eval_after_seconds = perf_counter() - eval_after_started
            _log_eval_metrics(tracker, "eval/after", eval_after)
            run_losses = train_metrics.losses
            periodic_evals = train_metrics.evals
        finally:
            tracker.finish()
    else:
        run = _run_stream_experiment(
            model_config,
            train_stream=train_stream,
            eval_stream=eval_stream,
            batch_size=batch_size,
            seq_len=seq_len,
            steps=steps,
            lr=lr,
            weight_decay=weight_decay,
            eval_batches=eval_batches,
            tracker_settings=tracker_settings,
        )
        run_losses = run.train_losses
        eval_before = run.eval_before
        eval_after = run.eval_after
        periodic_evals = []
        eval_before_seconds = run.eval_before_seconds
        train_seconds = run.train_seconds
        eval_after_seconds = run.eval_after_seconds
    total_seconds = perf_counter() - run_started
    return TinyStoriesRunReport(
        model_config=model_config,
        dataset_root=str(dataset_dir),
        train_split=train_split,
        eval_split=eval_split,
        tokenizer_vocab_size=tokenizer_vocab_size,
        tokenizer_dir=str(tokenizer_artifact.directory),
        tokenizer_created=tokenizer_artifact.created,
        train_losses=run_losses,
        periodic_evals=periodic_evals,
        eval_before=eval_before,
        eval_after=eval_after,
        train_token_count=len(train_stream),
        eval_token_count=len(eval_stream),
        train_document_count=max_train_docs,
        eval_document_count=max_eval_docs,
        setup_seconds=setup_seconds,
        train_seconds=train_seconds,
        eval_before_seconds=eval_before_seconds,
        periodic_eval_seconds=periodic_eval_seconds,
        eval_after_seconds=eval_after_seconds,
        total_seconds=total_seconds,
    )
