from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from tinygrad import Tensor, dtypes

from chimera.data.tokenizer import RustBPETokenizer


def encode_documents(
    tokenizer: RustBPETokenizer,
    texts: Iterable[str],
) -> list[list[int]]:
    bos = tokenizer.get_bos_token_id()
    return [tokenizer.encode(text, prepend=bos) for text in texts]


def flatten_tokenized_documents(tokenized_docs: Iterable[list[int]]) -> np.ndarray:
    flat: list[int] = []
    for doc in tokenized_docs:
        flat.extend(doc)
    return np.asarray(flat, dtype=np.int32)


def build_next_token_batch(
    token_stream: np.ndarray,
    batch_size: int,
    seq_len: int,
    offset: int = 0,
) -> tuple[Tensor, Tensor]:
    needed = batch_size * seq_len + 1
    assert len(token_stream) >= offset + needed
    window = token_stream[offset : offset + needed]
    inputs = []
    targets = []
    for row in range(batch_size):
        start = row * seq_len
        stop = start + seq_len
        inputs.append(window[start:stop])
        targets.append(window[start + 1 : stop + 1])
    return (
        Tensor(np.stack(inputs), dtype=dtypes.int32),
        Tensor(np.stack(targets), dtype=dtypes.int32),
    )
