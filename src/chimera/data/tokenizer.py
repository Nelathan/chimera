from __future__ import annotations

import pickle
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import rustbpe
import tiktoken

SPECIAL_TOKENS = [
    "<|bos|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|python_start|>",
    "<|python_end|>",
    "<|output_start|>",
    "<|output_end|>",
]

SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| """
    r"""?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

DEFAULT_TOKENIZER_ROOT = Path("artifacts/tokenizers")
LOCAL_TEXT_TOKENIZER_ROOT = DEFAULT_TOKENIZER_ROOT / "local-text"
TINYSTORIES_TOKENIZER_ROOT = DEFAULT_TOKENIZER_ROOT / "tinystories-gpt4-clean"


@dataclass(frozen=True)
class TokenizerArtifact:
    tokenizer: RustBPETokenizer
    directory: Path
    created: bool


class RustBPETokenizer:
    """Adapted from nanochat's RustBPE+tiktoken tokenizer path."""

    def __init__(self, enc: tiktoken.Encoding, bos_token: str = "<|bos|>") -> None:
        self.enc = enc
        self.bos_token_id = self.encode_special(bos_token)

    @classmethod
    def train_from_iterator(
        cls,
        text_iterator: Iterable[str],
        vocab_size: int,
    ) -> RustBPETokenizer:
        tokenizer = rustbpe.Tokenizer()
        vocab_size_no_special = vocab_size - len(SPECIAL_TOKENS)
        assert vocab_size_no_special >= 256
        tokenizer.train_from_iterator(text_iterator, vocab_size_no_special, pattern=SPLIT_PATTERN)
        pattern = tokenizer.get_pattern()
        mergeable_ranks = {bytes(k): v for k, v in tokenizer.get_mergeable_ranks()}
        tokens_offset = len(mergeable_ranks)
        special_tokens = {name: tokens_offset + i for i, name in enumerate(SPECIAL_TOKENS)}
        enc = tiktoken.Encoding(
            name="chimera-rustbpe",
            pat_str=pattern,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        return cls(enc)

    @classmethod
    def from_directory(cls, tokenizer_dir: str) -> RustBPETokenizer:
        pickle_path = Path(tokenizer_dir) / "tokenizer.pkl"
        with pickle_path.open("rb") as handle:
            enc = pickle.load(handle)
        return cls(enc)

    def save(self, tokenizer_dir: str) -> None:
        output = Path(tokenizer_dir)
        output.mkdir(parents=True, exist_ok=True)
        pickle_path = output / "tokenizer.pkl"
        with pickle_path.open("wb") as handle:
            pickle.dump(self.enc, handle)

    def get_vocab_size(self) -> int:
        return self.enc.n_vocab

    def get_special_tokens(self) -> set[str]:
        return self.enc.special_tokens_set

    @lru_cache(maxsize=32)
    def encode_special(self, text: str) -> int:
        return self.enc.encode_single_token(text)

    def get_bos_token_id(self) -> int:
        return self.bos_token_id

    def encode(
        self,
        text: str | list[str],
        prepend: int | str | None = None,
        append: int | str | None = None,
        num_threads: int = 8,
    ) -> list[int] | list[list[int]]:
        prepend_id = (
            None
            if prepend is None
            else prepend if isinstance(prepend, int) else self.encode_special(prepend)
        )
        append_id = (
            None
            if append is None
            else append if isinstance(append, int) else self.encode_special(append)
        )

        if isinstance(text, str):
            ids = self.enc.encode_ordinary(text)
            if prepend_id is not None:
                ids.insert(0, prepend_id)
            if append_id is not None:
                ids.append(append_id)
            return ids

        ids = self.enc.encode_ordinary_batch(text, num_threads=num_threads)
        for row in ids:
            if prepend_id is not None:
                row.insert(0, prepend_id)
            if append_id is not None:
                row.append(append_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        return self.enc.decode(ids)


def train_tokenizer_from_texts(texts: Iterable[str], vocab_size: int) -> RustBPETokenizer:
    return RustBPETokenizer.train_from_iterator(iter(texts), vocab_size=vocab_size)


def tokenizer_dir_for_vocab(
    vocab_size: int,
    root_dir: str | Path | None = DEFAULT_TOKENIZER_ROOT,
) -> Path:
    base_dir = DEFAULT_TOKENIZER_ROOT if root_dir is None else Path(root_dir)
    return base_dir / f"vocab-{vocab_size}"


def save_tokenizer_artifacts(tokenizer: RustBPETokenizer, output_dir: str | Path) -> None:
    output = Path(output_dir)
    tokenizer.save(str(output))
    token_bytes = compute_token_bytes(tokenizer)
    (output / "token_bytes.txt").write_text(
        "\n".join(str(x) for x in token_bytes),
        encoding="utf-8",
    )


def ensure_tokenizer_for_vocab(
    texts: Iterable[str],
    vocab_size: int,
    root_dir: str | Path | None = DEFAULT_TOKENIZER_ROOT,
) -> TokenizerArtifact:
    output_dir = tokenizer_dir_for_vocab(vocab_size=vocab_size, root_dir=root_dir)
    pickle_path = output_dir / "tokenizer.pkl"
    if pickle_path.exists():
        return TokenizerArtifact(
            tokenizer=RustBPETokenizer.from_directory(str(output_dir)),
            directory=output_dir,
            created=False,
        )

    tokenizer = train_tokenizer_from_texts(texts, vocab_size=vocab_size)
    save_tokenizer_artifacts(tokenizer, output_dir)
    return TokenizerArtifact(tokenizer=tokenizer, directory=output_dir, created=True)


def compute_token_bytes(tokenizer: RustBPETokenizer) -> list[int]:
    vocab_size = tokenizer.get_vocab_size()
    special_set = tokenizer.get_special_tokens()
    token_strings = [tokenizer.decode([token_id]) for token_id in range(vocab_size)]
    token_bytes: list[int] = []
    for token_str in token_strings:
        if token_str in special_set:
            token_bytes.append(0)
        else:
            token_bytes.append(len(token_str.encode("utf-8")))
    return token_bytes
