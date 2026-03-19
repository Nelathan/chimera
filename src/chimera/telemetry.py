from __future__ import annotations

import importlib
import importlib.util
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Literal

TrackerBackend = Literal["none", "trackio", "wandb"]
TrackerChoice = Literal["auto", "none", "trackio", "wandb"]


@dataclass(frozen=True)
class TrackerSettings:
    backend: TrackerBackend
    project: str = "chimera"
    run_name: str | None = None
    group: str | None = None


class BaseTracker:
    def log(self, metrics: dict[str, Any]) -> None:
        return

    def finish(self) -> None:
        return


class NullTracker(BaseTracker):
    pass


class ModuleTracker(BaseTracker):
    def __init__(self, module, *, supports_step: bool = False) -> None:
        self.module = module
        self.supports_step = supports_step

    def log(self, metrics: dict[str, Any]) -> None:
        self.module.log(metrics)

    def finish(self) -> None:
        finish = getattr(self.module, "finish", None)
        if finish is not None:
            finish()


def _config_payload(config: Any) -> Any:
    if is_dataclass(config):
        return asdict(config)
    return config


def create_tracker(settings: TrackerSettings, *, config: Any) -> BaseTracker:
    if settings.backend == "none":
        return NullTracker()
    if settings.backend == "trackio":
        module = importlib.import_module("trackio")
        module.init(
            project=settings.project,
            name=settings.run_name,
            group=settings.group,
            config=_config_payload(config),
        )
        return ModuleTracker(module)
    if settings.backend == "wandb":
        module = importlib.import_module("wandb")
        module.init(
            project=settings.project,
            name=settings.run_name,
            group=settings.group,
            config=_config_payload(config),
        )
        return ModuleTracker(module)
    raise ValueError(f"unknown tracker backend: {settings.backend}")


def tracker_is_available(backend: TrackerBackend) -> bool:
    module_name = {"trackio": "trackio", "wandb": "wandb", "none": None}[backend]
    if module_name is None:
        return True
    return importlib.util.find_spec(module_name) is not None


def resolve_tracker_backend(choice: TrackerChoice) -> TrackerBackend:
    if choice != "auto":
        return choice
    return "trackio" if tracker_is_available("trackio") else "none"
