from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from chimera.data.tinystories import (
    TINYSTORIES_SPLITS,
    encode_tinystories_split,
    ensure_tinystories_token_stream,
    ensure_tinystories_tokenizer,
    iter_tinystories_texts,
    list_tinystories_parquet_files,
    load_tinystories_token_stream,
    token_stream_path_for_split,
)


def write_fixture_parquet(output: Path, texts: list[str]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({"text": texts})
    pq.write_table(table, output)


def test_list_tinystories_parquet_files_finds_fixture_files(tmp_path: Path) -> None:
    first = tmp_path / "data" / "train-00000.parquet"
    second = tmp_path / "data" / "train-00001.parquet"
    write_fixture_parquet(first, ["a", "b"])
    write_fixture_parquet(second, ["c"])

    files = list_tinystories_parquet_files(tmp_path)

    assert files == [first, second]


def test_iter_tinystories_texts_respects_row_ranges(tmp_path: Path) -> None:
    texts = [f"story-{idx}" for idx in range(20_005)]
    write_fixture_parquet(tmp_path / "data" / "stories.parquet", texts)

    test_rows = list(iter_tinystories_texts("test", dataset_root=tmp_path))
    val_rows = list(iter_tinystories_texts("val", dataset_root=tmp_path))
    train_rows = list(iter_tinystories_texts("train", dataset_root=tmp_path))

    assert TINYSTORIES_SPLITS["test"].start == 0
    assert test_rows[0] == "story-0"
    assert test_rows[-1] == "story-9999"
    assert val_rows[0] == "story-10000"
    assert val_rows[-1] == "story-19999"
    assert train_rows == ["story-20000", "story-20001", "story-20002", "story-20003", "story-20004"]


def test_ensure_tinystories_tokenizer_uses_train_split_cache(tmp_path: Path) -> None:
    texts = [f"story-{idx}" for idx in range(20_032)]
    dataset_root = tmp_path / "dataset"
    tokenizer_root = tmp_path / "tokenizers"
    write_fixture_parquet(dataset_root / "data" / "stories.parquet", texts)

    first = ensure_tinystories_tokenizer(
        300,
        dataset_root=dataset_root,
        tokenizer_root=tokenizer_root,
    )
    second = ensure_tinystories_tokenizer(
        300,
        dataset_root=dataset_root,
        tokenizer_root=tokenizer_root,
    )

    assert first.created is True
    assert second.created is False
    assert "story-20000" in second.tokenizer.decode(second.tokenizer.encode("story-20000"))


def test_encode_tinystories_split_returns_flat_token_stream(tmp_path: Path) -> None:
    texts = [f"story-{idx}" for idx in range(20_010)]
    dataset_root = tmp_path / "dataset"
    tokenizer_root = tmp_path / "tokenizers"
    write_fixture_parquet(dataset_root / "data" / "stories.parquet", texts)
    artifact = ensure_tinystories_tokenizer(
        300,
        dataset_root=dataset_root,
        tokenizer_root=tokenizer_root,
    )

    stream = encode_tinystories_split(
        "train",
        artifact.tokenizer,
        dataset_root=dataset_root,
        max_docs=4,
    )

    assert stream.ndim == 1
    assert len(stream) > 4


def test_ensure_tinystories_token_stream_reuses_saved_npy(tmp_path: Path) -> None:
    texts = [f"story-{idx}" for idx in range(20_020)]
    dataset_root = tmp_path / "dataset"
    tokenizer_root = tmp_path / "tokenizers"
    token_stream_root = tmp_path / "token-streams"
    write_fixture_parquet(dataset_root / "data" / "stories.parquet", texts)

    first = ensure_tinystories_token_stream(
        "train",
        vocab_size=300,
        dataset_root=dataset_root,
        tokenizer_root=tokenizer_root,
        token_stream_root=token_stream_root,
        max_docs=4,
    )
    second = ensure_tinystories_token_stream(
        "train",
        vocab_size=300,
        dataset_root=dataset_root,
        tokenizer_root=tokenizer_root,
        token_stream_root=token_stream_root,
        max_docs=999,
    )

    assert first != second
    realized_vocab = ensure_tinystories_tokenizer(
        300,
        dataset_root=dataset_root,
        tokenizer_root=tokenizer_root,
    ).tokenizer.get_vocab_size()
    assert first == token_stream_path_for_split(
        "train",
        vocab_size=realized_vocab,
        token_stream_root=token_stream_root,
        max_docs=4,
    )
    assert second == token_stream_path_for_split(
        "train",
        vocab_size=realized_vocab,
        token_stream_root=token_stream_root,
        max_docs=999,
    )
    stream = load_tinystories_token_stream(
        "train",
        vocab_size=realized_vocab,
        token_stream_root=token_stream_root,
        max_docs=4,
    )
    larger_stream = load_tinystories_token_stream(
        "train",
        vocab_size=realized_vocab,
        token_stream_root=token_stream_root,
        max_docs=999,
    )
    assert stream.ndim == 1
    assert len(stream) > 4
    assert len(larger_stream) > len(stream)
