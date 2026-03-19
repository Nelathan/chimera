from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from chimera.config import ModelConfig, with_vocab_size
from chimera.data import LOCAL_TEXT_TOKENIZER_ROOT, encode_documents, ensure_tokenizer_for_vocab
from chimera.data.batching import flatten_tokenized_documents
from chimera.loop import LocalEvalMetrics, evaluate_local_ce, run_local_training_loop
from chimera.model import ChimeraModel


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
    model = ChimeraModel(model_config)
    eval_before = evaluate_local_ce(
        model,
        token_stream=stream,
        batch_size=batch_size,
        seq_len=seq_len,
        max_batches=eval_batches,
    )
    train_metrics = run_local_training_loop(
        model,
        token_stream=stream,
        batch_size=batch_size,
        seq_len=seq_len,
        steps=steps,
        lr=lr,
        weight_decay=weight_decay,
    )
    eval_after = evaluate_local_ce(
        model,
        token_stream=stream,
        batch_size=batch_size,
        seq_len=seq_len,
        max_batches=eval_batches,
    )
    return LocalTextRunReport(
        model_config=model_config,
        tokenizer_vocab_size=tokenizer.get_vocab_size(),
        tokenizer_dir=str(tokenizer_artifact.directory),
        tokenizer_created=tokenizer_artifact.created,
        train_losses=train_metrics.losses,
        eval_before=eval_before,
        eval_after=eval_after,
        token_count=len(stream),
        document_count=len(clean_texts),
    )
