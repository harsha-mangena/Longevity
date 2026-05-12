from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import NewType, Protocol

JobHandle = NewType("JobHandle", str)


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class Workload(Protocol):
    workload_id: str
    checkpoint_cost: int
    resume_cost: int

    @property
    def remaining_time(self) -> int: ...

    def run_for(self, time_units: int) -> int: ...

    def checkpoint(self, path: Path) -> None: ...

    def resume(self, path: Path) -> None: ...


@dataclass(frozen=True)
class JobStatus:
    handle: JobHandle
    state: JobState
    priority: str
    submitted_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    credits_used: int


@dataclass(frozen=True)
class AllocationSnapshot:
    running: list[JobHandle]
    queued: list[JobHandle]
    credits_used: int
    credit_budget: int
    timestamp: datetime


@dataclass(frozen=True)
class AdmissionRecord:
    handle: JobHandle
    priority: str
    candidate_priorities: list[str]
    timestamp: datetime
