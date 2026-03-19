"""Tokenizer and local data-loop utilities."""

from chimera.data.batching import build_next_token_batch, encode_documents
from chimera.data.tinystories import (
    TINYSTORIES_DATASET_ROOT,
    TINYSTORIES_REPO_ID,
    TINYSTORIES_SPLITS,
    ensure_tinystories_dataset,
    ensure_tinystories_tokenizer,
    iter_tinystories_texts,
    list_tinystories_parquet_files,
)
from chimera.data.tokenizer import (
    DEFAULT_TOKENIZER_ROOT,
    LOCAL_TEXT_TOKENIZER_ROOT,
    RustBPETokenizer,
    TINYSTORIES_TOKENIZER_ROOT,
    TokenizerArtifact,
    compute_token_bytes,
    ensure_tokenizer_for_vocab,
    save_tokenizer_artifacts,
    tokenizer_dir_for_vocab,
    train_tokenizer_from_texts,
)

__all__ = [
    "DEFAULT_TOKENIZER_ROOT",
    "LOCAL_TEXT_TOKENIZER_ROOT",
    "RustBPETokenizer",
    "TINYSTORIES_DATASET_ROOT",
    "TINYSTORIES_REPO_ID",
    "TINYSTORIES_SPLITS",
    "TINYSTORIES_TOKENIZER_ROOT",
    "TokenizerArtifact",
    "build_next_token_batch",
    "compute_token_bytes",
    "encode_documents",
    "ensure_tinystories_dataset",
    "ensure_tinystories_tokenizer",
    "ensure_tokenizer_for_vocab",
    "iter_tinystories_texts",
    "list_tinystories_parquet_files",
    "save_tokenizer_artifacts",
    "tokenizer_dir_for_vocab",
    "train_tokenizer_from_texts",
]
