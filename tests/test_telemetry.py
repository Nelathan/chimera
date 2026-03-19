from __future__ import annotations

from dataclasses import dataclass

from chimera.telemetry import (
    TrackerSettings,
    create_tracker,
    resolve_tracker_backend,
)


@dataclass(frozen=True)
class FakeConfig:
    name: str
    width: int


class FakeTrackioModule:
    def __init__(self) -> None:
        self.init_kwargs = None
        self.logged: list[dict[str, float]] = []
        self.finished = False

    def init(self, **kwargs) -> None:
        self.init_kwargs = kwargs

    def log(self, metrics) -> None:
        self.logged.append(metrics)

    def finish(self) -> None:
        self.finished = True


def test_create_trackio_tracker_initializes_logs_and_finishes(monkeypatch) -> None:
    fake_module = FakeTrackioModule()
    monkeypatch.setattr("importlib.import_module", lambda name: fake_module)

    tracker = create_tracker(
        TrackerSettings(
            backend="trackio",
            project="chimera",
            run_name="run-1",
            group="proxy",
        ),
        config=FakeConfig(name="chimera-proxy", width=128),
    )
    tracker.log({"train/loss": 1.0})
    tracker.finish()

    assert fake_module.init_kwargs["project"] == "chimera"
    assert fake_module.init_kwargs["name"] == "run-1"
    assert fake_module.init_kwargs["group"] == "proxy"
    assert fake_module.init_kwargs["config"] == {"name": "chimera-proxy", "width": 128}
    assert fake_module.logged == [{"train/loss": 1.0}]
    assert fake_module.finished is True


def test_resolve_tracker_backend_prefers_trackio_when_available(monkeypatch) -> None:
    monkeypatch.setattr(
        "chimera.telemetry.tracker_is_available",
        lambda backend: backend == "trackio",
    )
    assert resolve_tracker_backend("auto") == "trackio"
    assert resolve_tracker_backend("none") == "none"
