from __future__ import annotations

from chimera.data.tokenizer import compute_token_bytes, train_tokenizer_from_texts


def test_rustbpe_tokenizer_roundtrip_and_vocab() -> None:
    texts = [
        "hello world",
        "chimera likes tiny tools",
        "mamba attention residuals",
        "numbers 12 34 56",
    ] * 8
    tokenizer = train_tokenizer_from_texts(texts, vocab_size=300)
    encoded = tokenizer.encode("hello world", prepend=tokenizer.get_bos_token_id())
    decoded = tokenizer.decode(encoded[1:])
    assert decoded == "hello world"
    assert tokenizer.get_vocab_size() == 300
    assert "<|bos|>" in tokenizer.get_special_tokens()


def test_compute_token_bytes_matches_vocab_size() -> None:
    texts = ["alpha beta gamma", "delta epsilon zeta"] * 8
    tokenizer = train_tokenizer_from_texts(texts, vocab_size=300)
    token_bytes = compute_token_bytes(tokenizer)
    assert len(token_bytes) == tokenizer.get_vocab_size()
    assert token_bytes[tokenizer.get_bos_token_id()] == 0

