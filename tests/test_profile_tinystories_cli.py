from __future__ import annotations

from dataclasses import dataclass

from chimera.profile_tinystories_cli import main


@dataclass
class FakeConfig:
    name: str


@dataclass
class FakeLayerProfile:
    name: str
    kind: str
    seconds: float


@dataclass
class FakeForwardProfile:
    entries: list[FakeLayerProfile]
    total_seconds: float


@dataclass
class FakeTrainStepProfile:
    loss: float
    forward_seconds: float
    loss_seconds: float
    backward_seconds: float
    optimizer_seconds: float
    total_seconds: float


@dataclass
class FakeReport:
    model_config: FakeConfig
    dataset_root: str
    train_split: str
    tokenizer_vocab_size: int
    tokenizer_dir: str
    tokenizer_created: bool
    train_document_count: int
    train_token_count: int
    batch_size: int
    seq_len: int
    forward_profile: FakeForwardProfile
    train_step_profile: FakeTrainStepProfile


def test_profile_tinystories_cli_emits_json(monkeypatch, capsys) -> None:
    report = FakeReport(
        model_config=FakeConfig(name="chimera-proxy"),
        dataset_root="artifacts/datasets/tinystories-gpt4-clean",
        train_split="train",
        tokenizer_vocab_size=16000,
        tokenizer_dir="artifacts/tokenizers/tinystories-gpt4-clean/vocab-16000",
        tokenizer_created=False,
        train_document_count=32,
        train_token_count=5620,
        batch_size=1,
        seq_len=4,
        forward_profile=FakeForwardProfile(
            entries=[FakeLayerProfile(name="layer_00", kind="mamba", seconds=1.0)],
            total_seconds=2.0,
        ),
        train_step_profile=FakeTrainStepProfile(
            loss=9.0,
            forward_seconds=1.0,
            loss_seconds=0.1,
            backward_seconds=2.0,
            optimizer_seconds=0.5,
            total_seconds=3.6,
        ),
    )
    captured_kwargs = {}

    def fake_profile(*args, **kwargs):
        captured_kwargs.update(kwargs)
        return report

    monkeypatch.setattr(
        "sys.argv",
        [
            "chimera-profile-tinystories",
            "--config",
            "proxy",
            "--batch-size",
            "1",
            "--seq-len",
            "4",
            "--max-train-docs",
            "32",
        ],
    )
    monkeypatch.setattr(
        "chimera.profile_tinystories_cli.profile_tinystories_step",
        fake_profile,
    )

    main()

    stdout = capsys.readouterr().out
    assert '"train_token_count": 5620' in stdout
    assert '"kind": "mamba"' in stdout
    assert captured_kwargs["max_train_docs"] == 32
