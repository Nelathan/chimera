from __future__ import annotations

from pathlib import Path

from chimera.data import tinystories_cli


def test_tinystories_cli_prepares_dataset_and_tokenizer(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    dataset_root = tmp_path / "dataset"
    tokenizer_root = tmp_path / "tokenizers"

    class FakeTokenizer:
        def get_vocab_size(self) -> int:
            return 300

    class FakeArtifact:
        created = True
        directory = tokenizer_root / "vocab-300"
        tokenizer = FakeTokenizer()

    monkeypatch.setattr(
        "sys.argv",
        [
            "chimera-prepare-tinystories",
            "--dataset-root",
            str(dataset_root),
            "--tokenizer-root",
            str(tokenizer_root),
            "--vocab-size",
            "300",
        ],
    )
    monkeypatch.setattr(
        tinystories_cli,
        "ensure_tinystories_dataset",
        lambda cache_root: Path(cache_root),
    )
    monkeypatch.setattr(
        tinystories_cli,
        "ensure_tinystories_tokenizer",
        lambda vocab_size, dataset_root, tokenizer_root: FakeArtifact(),
    )

    tinystories_cli.main()

    stdout = capsys.readouterr().out
    assert f"dataset_root={dataset_root}" in stdout
    assert f"tokenizer_trained={tokenizer_root / 'vocab-300'}" in stdout
