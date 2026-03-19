from __future__ import annotations

from tinygrad import Tensor

from chimera.data import encode_documents, train_tokenizer_from_texts
from chimera.data.batching import flatten_tokenized_documents
from chimera.loop import run_local_training_loop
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
