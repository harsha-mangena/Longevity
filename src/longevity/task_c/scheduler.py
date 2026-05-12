from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .audit import AuditLog
from .configuration import PriorityConfig, load_priority_config
from .errors import BudgetExceededError, InvalidPriorityError, UnknownJobError
from .models import AdmissionRecord, AllocationSnapshot, JobHandle, JobState, JobStatus, Workload


@dataclass
class Job:
    handle: JobHandle
    workload: Workload
    priority: str
    state: JobState
    submitted_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    credits_used: int = 0
    submission_index: int = 0
    checkpoint_path: Path | None = None


class Scheduler:
    def __init__(
        self,
        priority_config: PriorityConfig | None = None,
        audit_log: AuditLog | None = None,
        checkpoint_dir: str | Path | None = None,
        credit_budget: int = 10000,
        time_slice: int = 1,
    ) -> None:
        if time_slice <= 0:
            raise ValueError("time_slice must be > 0")
        if credit_budget <= 0:
            raise ValueError("credit_budget must be > 0")

        self._priority_config = priority_config or load_priority_config()
        self._audit_log = audit_log or AuditLog("task_c_audit.log")
        self._checkpoint_dir = Path(checkpoint_dir or "task_c_checkpoints")
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._credit_budget = credit_budget
        self._time_slice = time_slice

        self._jobs: dict[JobHandle, Job] = {}
        self._queue: list[JobHandle] = []
        self._running: JobHandle | None = None
        self._submission_counter = 0
        self._credits_used = 0
        self._admission_history: list[AdmissionRecord] = []

    @property
    def admission_history(self) -> list[AdmissionRecord]:
        return list(self._admission_history)

    def submit(self, workload: Workload, priority: str) -> JobHandle:
        try:
            self._priority_config.validate(priority)
        except ValueError as exc:
            raise InvalidPriorityError(str(exc)) from exc

        handle = JobHandle(str(uuid4()))
        job = Job(
            handle=handle,
            workload=workload,
            priority=priority,
            state=JobState.QUEUED,
            submitted_at=_utc_now(),
            submission_index=self._submission_counter,
        )
        self._submission_counter += 1
        self._jobs[handle] = job
        self._queue.append(handle)
        self._audit_log.append("submitted", yielded=[], admitted=[str(handle)])

        if self._running is not None:
            self._maybe_preempt_for_new_job(handle)

        return handle

    def cancel(self, handle: JobHandle) -> None:
        job = self._get_job(handle)
        if job.state in (JobState.CANCELLED, JobState.COMPLETED):
            return

        if self._running == handle:
            self._running = None
        if handle in self._queue:
            self._queue.remove(handle)

        job.state = JobState.CANCELLED
        job.completed_at = _utc_now()
        self._audit_log.append("cancelled", yielded=[str(handle)], admitted=[])

    def status(self, handle: JobHandle) -> JobStatus:
        job = self._get_job(handle)
        return JobStatus(
            handle=handle,
            state=job.state,
            priority=job.priority,
            submitted_at=job.submitted_at,
            started_at=job.started_at,
            completed_at=job.completed_at,
            credits_used=job.credits_used,
        )

    def current_allocations(self) -> AllocationSnapshot:
        running = [self._running] if self._running is not None else []
        return AllocationSnapshot(
            running=running,
            queued=list(self._queue),
            credits_used=self._credits_used,
            credit_budget=self._credit_budget,
            timestamp=_utc_now(),
        )

    def run_steps(self, steps: int) -> None:
        for _ in range(steps):
            if not self._has_runnable_jobs():
                return
            self._run_once()

    def run_until_complete(self) -> None:
        while self._has_runnable_jobs():
            self._run_once()

    def _run_once(self) -> None:
        if self._running is None:
            self._start_next_job()
            if self._running is None:
                return

        if self._should_preempt():
            self._checkpoint_running("preempted")
            return

        self._run_slice()

    def _has_runnable_jobs(self) -> bool:
        if self._running is not None:
            return True
        return any(
            self._jobs[handle].state in (JobState.QUEUED, JobState.PAUSED)
            for handle in self._queue
        )

    def _start_next_job(self) -> None:
        selection = self._select_next_job()
        if selection is None:
            return
        handle, candidate_priorities = selection
        job = self._jobs[handle]

        if handle in self._queue:
            self._queue.remove(handle)

        job.state = JobState.RUNNING
        if job.started_at is None:
            job.started_at = _utc_now()

        if job.checkpoint_path is not None and job.checkpoint_path.exists():
            self._consume_credits(job, job.workload.resume_cost)
            job.workload.resume(job.checkpoint_path)
            self._audit_log.append("resumed", yielded=[], admitted=[str(handle)])

        self._running = handle
        self._admission_history.append(
            AdmissionRecord(
                handle=handle,
                priority=job.priority,
                candidate_priorities=candidate_priorities,
                timestamp=_utc_now(),
            )
        )
        self._audit_log.append("admitted", yielded=[], admitted=[str(handle)])

    def _select_next_job(self) -> tuple[JobHandle, list[str]] | None:
        if not self._queue:
            return None
        candidates = [self._jobs[handle] for handle in self._queue]
        candidate_priorities = [job.priority for job in candidates]
        selected = min(
            candidates,
            key=lambda job: (self._priority_config.rank(job.priority), job.submission_index),
        )
        return selected.handle, candidate_priorities

    def _should_preempt(self) -> bool:
        if self._running is None or not self._queue:
            return False
        running_job = self._jobs[self._running]
        selection = self._select_next_job()
        if selection is None:
            return False
        next_handle, _ = selection
        next_job = self._jobs[next_handle]
        return self._priority_config.can_preempt(running_job.priority, next_job.priority)

    def _maybe_preempt_for_new_job(self, new_handle: JobHandle) -> None:
        if self._running is None:
            return
        running_job = self._jobs[self._running]
        new_job = self._jobs[new_handle]
        if self._priority_config.can_preempt(running_job.priority, new_job.priority):
            self._checkpoint_running("preempted")
            self._start_next_job()

    def _checkpoint_running(self, reason: str) -> None:
        if self._running is None:
            return
        job = self._jobs[self._running]
        job.state = JobState.PAUSED
        checkpoint_path = self._checkpoint_dir / f"{job.handle}.json"
        job.checkpoint_path = checkpoint_path
        job.workload.checkpoint(checkpoint_path)
        self._consume_credits(job, job.workload.checkpoint_cost)

        self._audit_log.append(reason, yielded=[str(job.handle)], admitted=[])
        self._queue.append(job.handle)
        self._running = None

    def _run_slice(self) -> None:
        if self._running is None:
            return
        job = self._jobs[self._running]
        consumed = job.workload.run_for(self._time_slice)
        if consumed:
            self._consume_credits(job, consumed)
        if job.workload.remaining_time <= 0:
            job.state = JobState.COMPLETED
            job.completed_at = _utc_now()
            self._audit_log.append("completed", yielded=[str(job.handle)], admitted=[])
            self._running = None

    def _consume_credits(self, job: Job, amount: int) -> None:
        if amount <= 0:
            return
        if self._credits_used + amount > self._credit_budget:
            raise BudgetExceededError("Credit budget exceeded")
        self._credits_used += amount
        job.credits_used += amount

    def _get_job(self, handle: JobHandle) -> Job:
        job = self._jobs.get(handle)
        if job is None:
            raise UnknownJobError("Unknown job handle")
        return job


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)
