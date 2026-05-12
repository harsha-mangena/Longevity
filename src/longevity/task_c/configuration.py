from __future__ import annotations

from importlib import resources
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class PriorityTier(BaseModel):
    name: str
    preemptible_by: list[str] = Field(default_factory=list)


class PriorityConfig(BaseModel):
    tiers: list[PriorityTier]

    def rank(self, name: str) -> int:
        for index, tier in enumerate(self.tiers):
            if tier.name == name:
                return index
        raise ValueError(f"Unknown priority: {name}")

    def can_preempt(self, running_priority: str, incoming_priority: str) -> bool:
        for tier in self.tiers:
            if tier.name == running_priority:
                return incoming_priority in tier.preemptible_by
        raise ValueError(f"Unknown priority: {running_priority}")

    def validate(self, name: str) -> None:
        _ = self.rank(name)


def _resource_path(filename: str) -> resources.abc.Traversable:
    return resources.files("longevity.task_c").joinpath("resources", filename)


def load_priority_config(path: Path | None = None) -> PriorityConfig:
    if path is None:
        with resources.as_file(_resource_path("priorities.yaml")) as resolved:
            data = _load_yaml(resolved)
    else:
        data = _load_yaml(path)
    return PriorityConfig.model_validate(data)


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        raise ValueError("Priority configuration is empty")
    return data
