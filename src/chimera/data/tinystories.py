from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from chimera.data.batching import flatten_tokenized_documents
from chimera.data.tokenizer import (
    TINYSTORIES_TOKENIZER_ROOT,
    TokenizerArtifact,
    ensure_tokenizer_for_vocab,
)

TINYSTORIES_REPO_ID = "karpathy/tinystories-gpt4-clean"
TINYSTORIES_DATASET_ROOT = Path("artifacts/datasets/tinystories-gpt4-clean")
TINYSTORIES_TEXT_COLUMN = "text"
TINYSTORIES_TOKEN_STREAM_ROOT = Path("artifacts/token_streams/tinystories-gpt4-clean")


@dataclass(frozen=True)
class RowRange:
    start: int
    stop: int | None


TINYSTORIES_SPLITS = {
    "test": RowRange(start=0, stop=10_000),
    "val": RowRange(start=10_000, stop=20_000),
    "train": RowRange(start=20_000, stop=None),
}


def ensure_tinystories_dataset(
    cache_root: str | Path = TINYSTORIES_DATASET_ROOT,
) -> Path:
    dataset_root = Path(cache_root)
    snapshot_download(
        repo_id=TINYSTORIES_REPO_ID,
        repo_type="dataset",
        allow_patterns=["*.parquet", "README.md", "dataset_infos.json"],
        local_dir=str(dataset_root),
    )
    return dataset_root


def list_tinystories_parquet_files(dataset_root: str | Path) -> list[Path]:
    parquet_files = sorted(Path(dataset_root).rglob("*.parquet"))
    assert parquet_files, f"no parquet files found under {dataset_root}"
    return parquet_files


def _iter_parquet_texts(
    parquet_files: list[Path],
    *,
    start: int,
    stop: int | None,
    text_column: str = TINYSTORIES_TEXT_COLUMN,
    batch_size: int = 1024,
) -> Iterator[str]:
    assert start >= 0
    row_cursor = 0
    for parquet_path in parquet_files:
        parquet_file = pq.ParquetFile(parquet_path)
        file_rows = parquet_file.metadata.num_rows
        file_start = max(0, start - row_cursor)
        file_stop = file_rows if stop is None else min(file_rows, stop - row_cursor)
        if file_start >= file_stop:
            row_cursor += file_rows
            continue

        emitted_rows = 0
        for batch in parquet_file.iter_batches(columns=[text_column], batch_size=batch_size):
            column = batch.column(0)
            batch_rows = len(column)
            batch_start = max(0, file_start - emitted_rows)
            batch_stop = min(batch_rows, file_stop - emitted_rows)
            if batch_start < batch_stop:
                for idx in range(batch_start, batch_stop):
                    text = column[idx].as_py()
                    if text:
                        yield text
            emitted_rows += batch_rows
            if emitted_rows >= file_stop:
                break

        row_cursor += file_rows
        if stop is not None and row_cursor >= stop:
            break


def iter_tinystories_texts(
    split: str,
    *,
    dataset_root: str | Path = TINYSTORIES_DATASET_ROOT,
    batch_size: int = 1024,
    max_docs: int | None = None,
) -> Iterator[str]:
    row_range = TINYSTORIES_SPLITS[split]
    parquet_files = list_tinystories_parquet_files(dataset_root)
    docs = _iter_parquet_texts(
        parquet_files,
        start=row_range.start,
        stop=row_range.stop,
        batch_size=batch_size,
    )
    if max_docs is None:
        yield from docs
        return

    for idx, text in enumerate(docs):
        if idx >= max_docs:
            break
        yield text


def load_tinystories_documents(
    split: str,
    *,
    dataset_root: str | Path = TINYSTORIES_DATASET_ROOT,
    batch_size: int = 1024,
    max_docs: int | None = None,
) -> list[str]:
    return list(
        iter_tinystories_texts(
            split,
            dataset_root=dataset_root,
            batch_size=batch_size,
            max_docs=max_docs,
        )
    )


def ensure_tinystories_tokenizer(
    vocab_size: int,
    *,
    dataset_root: str | Path = TINYSTORIES_DATASET_ROOT,
    tokenizer_root: str | Path = TINYSTORIES_TOKENIZER_ROOT,
    split: str = "train",
    max_docs: int | None = None,
) -> TokenizerArtifact:
    return ensure_tokenizer_for_vocab(
        iter_tinystories_texts(split=split, dataset_root=dataset_root, max_docs=max_docs),
        vocab_size=vocab_size,
        root_dir=tokenizer_root,
    )


def token_stream_path_for_split(
    split: str,
    *,
    vocab_size: int,
    token_stream_root: str | Path = TINYSTORIES_TOKEN_STREAM_ROOT,
    max_docs: int | None = None,
) -> Path:
    suffix = split if max_docs is None else f"{split}-docs-{max_docs}"
    return Path(token_stream_root) / f"vocab-{vocab_size}" / f"{suffix}.npy"


def encode_tinystories_split(
    split: str,
    tokenizer,
    *,
    dataset_root: str | Path = TINYSTORIES_DATASET_ROOT,
    max_docs: int | None = None,
) -> np.ndarray:
    bos = tokenizer.get_bos_token_id()
    tokenized = [
        tokenizer.encode(text, prepend=bos)
        for text in iter_tinystories_texts(split, dataset_root=dataset_root, max_docs=max_docs)
    ]
    return flatten_tokenized_documents(tokenized)


def ensure_tinystories_token_stream(
    split: str,
    *,
    vocab_size: int,
    dataset_root: str | Path = TINYSTORIES_DATASET_ROOT,
    tokenizer_root: str | Path = TINYSTORIES_TOKENIZER_ROOT,
    token_stream_root: str | Path = TINYSTORIES_TOKEN_STREAM_ROOT,
    max_tokenizer_docs: int | None = None,
    max_docs: int | None = None,
) -> Path:
    tokenizer_artifact = ensure_tinystories_tokenizer(
        vocab_size,
        dataset_root=dataset_root,
        tokenizer_root=tokenizer_root,
        max_docs=max_tokenizer_docs,
    )
    output_path = token_stream_path_for_split(
        split,
        vocab_size=tokenizer_artifact.tokenizer.get_vocab_size(),
        token_stream_root=token_stream_root,
        max_docs=max_docs,
    )
    if output_path.exists():
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    token_stream = encode_tinystories_split(
        split,
        tokenizer_artifact.tokenizer,
        dataset_root=dataset_root,
        max_docs=max_docs,
    )
    np.save(output_path, token_stream)
    return output_path


def load_tinystories_token_stream(
    split: str,
    *,
    vocab_size: int,
    token_stream_root: str | Path = TINYSTORIES_TOKEN_STREAM_ROOT,
    max_docs: int | None = None,
) -> np.ndarray:
    return np.load(
        token_stream_path_for_split(
            split,
            vocab_size=vocab_size,
            token_stream_root=token_stream_root,
            max_docs=max_docs,
        )
    )
