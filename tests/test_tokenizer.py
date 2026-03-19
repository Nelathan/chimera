from __future__ import annotations

from pathlib import Path

from chimera.data.tokenizer import (
    compute_token_bytes,
    ensure_tokenizer_for_vocab,
    tokenizer_dir_for_vocab,
    train_tokenizer_from_texts,
)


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


def test_ensure_tokenizer_for_vocab_reuses_cached_artifact(
    tmp_path: Path,
    monkeypatch,
) -> None:
    texts = ["cache this tokenizer well", "cache this tokenizer well"] * 8
    first = ensure_tokenizer_for_vocab(texts, vocab_size=300, root_dir=tmp_path)

    assert first.created is True
    assert first.directory == tokenizer_dir_for_vocab(300, tmp_path)

    sentinel = first.directory / "token_bytes.txt"
    sentinel.write_text("cached", encoding="utf-8")

    def fail_if_retrained(*args, **kwargs):
        raise AssertionError("unexpected tokenizer retrain")

    monkeypatch.setattr("chimera.data.tokenizer.train_tokenizer_from_texts", fail_if_retrained)
    second = ensure_tokenizer_for_vocab(["different text"], vocab_size=300, root_dir=tmp_path)

    assert second.created is False
    assert second.directory == first.directory
    assert sentinel.read_text(encoding="utf-8") == "cached"
