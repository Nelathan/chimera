from __future__ import annotations

from chimera.data import build_next_token_batch, encode_documents, train_tokenizer_from_texts
from chimera.data.batching import flatten_tokenized_documents
from chimera.model import ChimeraModel
from chimera.train import build_optimizer, ce_train_step
from tests.helpers import build_test_config


def tiny_train_config(vocab_size: int):
    return build_test_config(
        name="chimera-data-loop-test",
        vocab_size=vocab_size,
        d_model=16,
        n_layers=2,
        hidden_dim=32,
        inner_dim=32,
        state_dim=8,
        n_heads=4,
        block_size_layers=2,
    )


def test_local_data_loop_reaches_train_step() -> None:
    texts = [
        "the chimera proxy trains on short sequences",
        "mamba and attention residuals are being tested",
        "tiny tools are better for mechanistic work",
    ] * 8
    tokenizer = train_tokenizer_from_texts(texts, vocab_size=300)
    tokenized = encode_documents(tokenizer, texts)
    stream = flatten_tokenized_documents(tokenized)
    tokens, targets = build_next_token_batch(stream, batch_size=2, seq_len=8)

    model = ChimeraModel(tiny_train_config(vocab_size=tokenizer.get_vocab_size()))
    optimizer = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    result = ce_train_step(model, optimizer, tokens, targets)

    assert result.loss.numpy().item() > 0.0
    assert result.forward.logits.shape == (2, 8, tokenizer.get_vocab_size())
