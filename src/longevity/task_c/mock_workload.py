"""Mock workloads for testing the priority scheduler.

Provides :class:`MockWorkload`, a configurable workload implementation
that tracks checkpoint/resume counts and simulates runtime.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MockWorkload:
    workload_id: str
    total_runtime: int
    checkpoint_cost: int
    resume_cost: int
    remaining_time: int = field(init=False)
    checkpoint_count: int = field(default=0, init=False)
    resume_count: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.total_runtime < 0:
            raise ValueError("total_runtime must be >= 0")
        if self.checkpoint_cost < 0:
            raise ValueError("checkpoint_cost must be >= 0")
        if self.resume_cost < 0:
            raise ValueError("resume_cost must be >= 0")
        self.remaining_time = self.total_runtime

    def run_for(self, time_units: int) -> int:
        if time_units <= 0:
            return 0
        consumed = min(time_units, self.remaining_time)
        self.remaining_time -= consumed
        return consumed

    def checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_count += 1
        payload = {
            "remaining_time": self.remaining_time,
            "checkpoint_count": self.checkpoint_count,
            "resume_count": self.resume_count,
        }
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    def resume(self, path: Path) -> None:
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.remaining_time = int(payload.get("remaining_time", self.remaining_time))
        self.resume_count += 1
