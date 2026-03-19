from __future__ import annotations

from tinygrad import Tensor

from chimera.data import encode_documents, train_tokenizer_from_texts
from chimera.data.batching import flatten_tokenized_documents
from chimera.loop import (
    WarmupStableDecaySchedule,
    evaluate_local_ce,
    run_local_training_loop,
    run_local_training_loop_with_eval,
)
from chimera.model import ChimeraModel
from tests.helpers import build_test_config


def tiny_loop_config(vocab_size: int):
    return build_test_config(
        name="chimera-local-loop-test",
        vocab_size=vocab_size,
        d_model=8,
        n_layers=1,
        hidden_dim=16,
        inner_dim=16,
        state_dim=4,
        n_heads=2,
        block_size_layers=1,
    )


def test_local_training_loop_reduces_loss_on_tiny_corpus() -> None:
    Tensor.manual_seed(21)
    texts = ["chimera learns short patterns", "chimera learns short patterns"] * 16
    tokenizer = train_tokenizer_from_texts(texts, vocab_size=300)
    tokenized = encode_documents(tokenizer, texts)
    stream = flatten_tokenized_documents(tokenized)

    model = ChimeraModel(tiny_loop_config(vocab_size=tokenizer.get_vocab_size()))
    metrics = run_local_training_loop(
        model,
        token_stream=stream,
        batch_size=1,
        seq_len=6,
        steps=4,
        lr=3e-3,
        weight_decay=0.0,
    )

    assert len(metrics.losses) == 4
    assert metrics.losses[-1] < metrics.losses[0]


def test_local_eval_reports_loss_and_perplexity() -> None:
    Tensor.manual_seed(22)
    texts = ["chimera keeps eval simple", "chimera keeps eval simple"] * 12
    tokenizer = train_tokenizer_from_texts(texts, vocab_size=300)
    tokenized = encode_documents(tokenizer, texts)
    stream = flatten_tokenized_documents(tokenized)

    model = ChimeraModel(tiny_loop_config(vocab_size=tokenizer.get_vocab_size()))
    metrics = evaluate_local_ce(model, token_stream=stream, batch_size=1, seq_len=6, max_batches=2)

    assert metrics.batches == 2
    assert metrics.loss > 0.0
    assert metrics.perplexity > 1.0
    assert metrics.bpb > 0.0


def test_local_training_improves_eval_loss_on_tiny_corpus() -> None:
    Tensor.manual_seed(23)
    texts = ["chimera learns eval too", "chimera learns eval too"] * 16
    tokenizer = train_tokenizer_from_texts(texts, vocab_size=300)
    tokenized = encode_documents(tokenizer, texts)
    stream = flatten_tokenized_documents(tokenized)

    model = ChimeraModel(tiny_loop_config(vocab_size=tokenizer.get_vocab_size()))
    before = evaluate_local_ce(model, token_stream=stream, batch_size=1, seq_len=6, max_batches=2)
    run_local_training_loop(
        model,
        token_stream=stream,
        batch_size=1,
        seq_len=6,
        steps=4,
        lr=3e-3,
        weight_decay=0.0,
    )
    after = evaluate_local_ce(model, token_stream=stream, batch_size=1, seq_len=6, max_batches=2)

    assert after.loss < before.loss


def test_local_training_loop_with_eval_collects_periodic_metrics() -> None:
    Tensor.manual_seed(24)
    texts = ["chimera schedules evals", "chimera schedules evals"] * 12
    tokenizer = train_tokenizer_from_texts(texts, vocab_size=300)
    stream = flatten_tokenized_documents(encode_documents(tokenizer, texts))
    model = ChimeraModel(tiny_loop_config(vocab_size=tokenizer.get_vocab_size()))

    metrics = run_local_training_loop_with_eval(
        model,
        stream,
        stream,
        batch_size=1,
        seq_len=6,
        steps=4,
        lr=3e-3,
        weight_decay=0.0,
        eval_every=2,
        eval_batches=1,
        schedule=WarmupStableDecaySchedule(warmup_steps=1, stable_steps=1, decay_steps=2),
    )

    assert len(metrics.losses) == 4
    assert len(metrics.evals) >= 2
    assert metrics.evals[0].metrics.bpb > 0.0
    assert metrics.eval_seconds >= 0.0


def test_warmup_stable_decay_schedule_scales_learning_rate() -> None:
    schedule = WarmupStableDecaySchedule(
        warmup_steps=2,
        stable_steps=2,
        decay_steps=2,
        min_lr_scale=0.1,
    )

    assert schedule.total_steps == 6
    assert schedule.lr_scale(0) == 0.5
    assert schedule.lr_scale(1) == 1.0
    assert schedule.lr_scale(2) == 1.0
    assert schedule.lr_scale(3) == 1.0
    assert schedule.lr_scale(4) == 0.55
    assert schedule.lr_scale(5) == 0.1
    assert schedule.lr_scale(6) == 0.1
