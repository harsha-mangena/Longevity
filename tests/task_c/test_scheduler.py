"""Comprehensive tests for the Task C compute resource priority scheduler.

Covers unit tests for each public method, preemption correctness,
budget enforcement, audit logging, and the 50-workload stress test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from longevity.task_c import (
    AuditLog,
    BudgetExceededError,
    InvalidPriorityError,
    JobState,
    MockWorkload,
    Scheduler,
    UnknownJobError,
    load_priority_config,
)


# --- submit() ---

def test_submit_returns_handle(tmp_path: Path) -> None:
    """submit() must return a valid JobHandle string."""
    scheduler = _make_scheduler(tmp_path)
    handle = scheduler.submit(
        MockWorkload("job-1", total_runtime=3, checkpoint_cost=0, resume_cost=0),
        priority="standard",
    )
    assert isinstance(handle, str)
    assert len(handle) > 0


def test_submit_invalid_priority_raises(tmp_path: Path) -> None:
    """Unknown priority levels must raise InvalidPriorityError."""
    scheduler = _make_scheduler(tmp_path)
    with pytest.raises(InvalidPriorityError):
        scheduler.submit(
            MockWorkload("job-1", total_runtime=3, checkpoint_cost=0, resume_cost=0),
            priority="ultra-mega",
        )


# --- cancel() ---

def test_cancel_queued_job(tmp_path: Path) -> None:
    """Cancelling a queued job sets its state to CANCELLED."""
    scheduler = _make_scheduler(tmp_path)
    handle = scheduler.submit(
        MockWorkload("job-1", total_runtime=3, checkpoint_cost=0, resume_cost=0),
        priority="standard",
    )
    scheduler.cancel(handle)
    assert scheduler.status(handle).state == JobState.CANCELLED


def test_cancel_completed_job_is_noop(tmp_path: Path) -> None:
    """Cancelling an already-completed job should not raise."""
    scheduler = _make_scheduler(tmp_path)
    handle = scheduler.submit(
        MockWorkload("job-1", total_runtime=1, checkpoint_cost=0, resume_cost=0),
        priority="standard",
    )
    scheduler.run_until_complete()
    assert scheduler.status(handle).state == JobState.COMPLETED
    # Should not raise
    scheduler.cancel(handle)
    assert scheduler.status(handle).state == JobState.COMPLETED


# --- status() ---

def test_status_unknown_handle_raises(tmp_path: Path) -> None:
    """Querying status for an unknown handle must raise UnknownJobError."""
    scheduler = _make_scheduler(tmp_path)
    with pytest.raises(UnknownJobError):
        scheduler.status("nonexistent-handle")


def test_status_reflects_running_state(tmp_path: Path) -> None:
    """After run_steps(1), a submitted job should be RUNNING."""
    scheduler = _make_scheduler(tmp_path)
    handle = scheduler.submit(
        MockWorkload("job-1", total_runtime=5, checkpoint_cost=0, resume_cost=0),
        priority="standard",
    )
    scheduler.run_steps(1)
    status = scheduler.status(handle)
    assert status.state in (JobState.RUNNING, JobState.COMPLETED)


# --- current_allocations() ---

def test_current_allocations_snapshot(tmp_path: Path) -> None:
    """AllocationSnapshot must reflect queued and running jobs."""
    scheduler = _make_scheduler(tmp_path, credit_budget=500)
    scheduler.submit(
        MockWorkload("job-1", total_runtime=3, checkpoint_cost=0, resume_cost=0),
        priority="standard",
    )
    snapshot = scheduler.current_allocations()
    assert snapshot.credit_budget == 500
    assert len(snapshot.queued) >= 1


# --- Budget enforcement ---

def test_budget_exceeded_raises(tmp_path: Path) -> None:
    """Exceeding the credit budget must raise BudgetExceededError."""
    scheduler = _make_scheduler(tmp_path, credit_budget=2)
    scheduler.submit(
        MockWorkload("job-1", total_runtime=10, checkpoint_cost=0, resume_cost=0),
        priority="standard",
    )
    with pytest.raises(BudgetExceededError):
        scheduler.run_until_complete()


# --- Single job lifecycle ---

def test_single_job_completes(tmp_path: Path) -> None:
    """A single job should run to completion."""
    scheduler = _make_scheduler(tmp_path)
    wl = MockWorkload("job-1", total_runtime=3, checkpoint_cost=0, resume_cost=0)
    handle = scheduler.submit(wl, priority="standard")
    scheduler.run_until_complete()
    status = scheduler.status(handle)
    assert status.state == JobState.COMPLETED
    assert wl.remaining_time == 0


def test_credits_tracked_correctly(tmp_path: Path) -> None:
    """Credits consumed must match workload runtime."""
    scheduler = _make_scheduler(tmp_path)
    wl = MockWorkload("job-1", total_runtime=5, checkpoint_cost=0, resume_cost=0)
    handle = scheduler.submit(wl, priority="standard")
    scheduler.run_until_complete()
    assert scheduler.status(handle).credits_used == 5


# --- Audit log ---

def test_audit_log_recorded(tmp_path: Path) -> None:
    """Audit log must contain entries after job lifecycle."""
    audit_path = tmp_path / "audit.log"
    audit = AuditLog(audit_path)
    scheduler = Scheduler(
        audit_log=audit,
        checkpoint_dir=tmp_path / "checkpoints",
        credit_budget=1000,
    )
    scheduler.submit(
        MockWorkload("job-1", total_runtime=2, checkpoint_cost=0, resume_cost=0),
        priority="standard",
    )
    scheduler.run_until_complete()
    entries = audit.read_entries()
    assert len(entries) >= 2  # at least submitted + completed


# --- Preemption ---

def test_preemption_and_resume(tmp_path: Path) -> None:
    """Higher-priority job must preempt lower-priority, which resumes later."""
    audit = AuditLog(tmp_path / "audit.log")
    scheduler = Scheduler(
        audit_log=audit,
        checkpoint_dir=tmp_path / "checkpoints",
        credit_budget=1000,
    )

    low = MockWorkload("low", total_runtime=5, checkpoint_cost=1, resume_cost=1)
    high = MockWorkload("high", total_runtime=2, checkpoint_cost=1, resume_cost=1)

    low_handle = scheduler.submit(low, priority="opportunistic")
    scheduler.run_steps(1)

    scheduler.submit(high, priority="critical")
    scheduler.run_until_complete()

    assert scheduler.status(low_handle).state == JobState.COMPLETED
    assert low.checkpoint_count >= 1
    assert low.resume_count == low.checkpoint_count


def test_checkpoint_files_created(tmp_path: Path) -> None:
    """After preemption, a checkpoint file must exist on disk."""
    scheduler = Scheduler(
        audit_log=AuditLog(tmp_path / "audit.log"),
        checkpoint_dir=tmp_path / "checkpoints",
        credit_budget=1000,
    )

    low = MockWorkload("low", total_runtime=10, checkpoint_cost=1, resume_cost=1)
    high = MockWorkload("high", total_runtime=2, checkpoint_cost=1, resume_cost=1)

    scheduler.submit(low, priority="opportunistic")
    scheduler.run_steps(1)
    scheduler.submit(high, priority="critical")
    scheduler.run_until_complete()

    checkpoint_files = list((tmp_path / "checkpoints").glob("*.json"))
    assert len(checkpoint_files) >= 1


# --- 50-workload stress test ---

def test_stress_50_workloads(tmp_path: Path) -> None:
    """Verify three key properties with 50 workloads and interleaved arrivals.

    Unlike a batch-submit approach (which drains the queue in priority
    order and never triggers preemption), this test submits workloads
    in waves so that lower-priority jobs start running before higher-
    priority jobs arrive and preempt them.

    (a) Total credit usage never exceeds budget.
    (b) Higher priorities admit before lower.
    (c) No workload is killed — every yield is followed by resume.
    (d) Preemption is actually exercised (checkpoint_count > 0).
    """
    audit = AuditLog(tmp_path / "audit.log")
    scheduler = Scheduler(
        audit_log=audit,
        checkpoint_dir=tmp_path / "checkpoints",
        credit_budget=100000,
        time_slice=1,
    )

    workloads: list[MockWorkload] = []
    handles = []

    # --- Wave 1: 12 opportunistic jobs, let them start running ---
    for i in range(12):
        wl = MockWorkload(f"opp-{i}", total_runtime=8, checkpoint_cost=1, resume_cost=1)
        handles.append(scheduler.submit(wl, priority="opportunistic"))
        workloads.append(wl)

    scheduler.run_steps(3)  # One opportunistic starts, runs 3 ticks

    # --- Wave 2: 10 standard jobs injected mid-stream (preempt opportunistic) ---
    for i in range(10):
        wl = MockWorkload(f"std-{i}", total_runtime=5, checkpoint_cost=1, resume_cost=1)
        handles.append(scheduler.submit(wl, priority="standard"))
        workloads.append(wl)

    scheduler.run_steps(5)  # Standard jobs start, opportunistic preempted

    # --- Wave 3: 10 high-priority jobs (preempt standard) ---
    for i in range(10):
        wl = MockWorkload(f"high-{i}", total_runtime=4, checkpoint_cost=1, resume_cost=1)
        handles.append(scheduler.submit(wl, priority="high"))
        workloads.append(wl)

    scheduler.run_steps(4)  # High jobs start, standard preempted

    # --- Wave 4: 8 critical jobs (preempt high) ---
    for i in range(8):
        wl = MockWorkload(f"crit-{i}", total_runtime=3, checkpoint_cost=1, resume_cost=1)
        handles.append(scheduler.submit(wl, priority="critical"))
        workloads.append(wl)

    scheduler.run_steps(5)  # Critical jobs run, high preempted

    # --- Wave 5: 10 more mixed jobs, then drain everything ---
    for i in range(5):
        wl = MockWorkload(f"opp2-{i}", total_runtime=3, checkpoint_cost=1, resume_cost=1)
        handles.append(scheduler.submit(wl, priority="opportunistic"))
        workloads.append(wl)
    for i in range(5):
        wl = MockWorkload(f"std2-{i}", total_runtime=3, checkpoint_cost=1, resume_cost=1)
        handles.append(scheduler.submit(wl, priority="standard"))
        workloads.append(wl)

    scheduler.run_until_complete()

    # --- Assertions ---

    # (a) Total credit usage never exceeds budget
    snapshot = scheduler.current_allocations()
    assert snapshot.credits_used <= snapshot.credit_budget

    # (b) All 50 jobs completed
    assert len(handles) == 50
    for handle in handles:
        status = scheduler.status(handle)
        assert status.state == JobState.COMPLETED

    # (c) No workload is killed — every yield is followed by resume
    for workload in workloads:
        assert workload.resume_count == workload.checkpoint_count, (
            f"{workload.workload_id}: resume_count={workload.resume_count} "
            f"!= checkpoint_count={workload.checkpoint_count}"
        )

    # (d) Preemption was actually exercised — at least some workloads
    #     were checkpointed and resumed.
    total_checkpoints = sum(w.checkpoint_count for w in workloads)
    total_resumes = sum(w.resume_count for w in workloads)
    assert total_checkpoints > 0, (
        f"Expected non-zero preemption events but got "
        f"checkpoint_count={total_checkpoints}, resume_count={total_resumes}"
    )
    assert total_resumes > 0

    # (b continued) Higher priorities admitted before lower
    config = load_priority_config()
    for record in scheduler.admission_history:
        ranks = [config.rank(name) for name in record.candidate_priorities]
        assert config.rank(record.priority) == min(ranks)

    # Audit log is populated
    assert audit.path.exists()
    assert audit.read_entries()


# --- MockWorkload validation ---

def test_mock_workload_negative_runtime_raises() -> None:
    """Negative total_runtime must raise ValueError."""
    with pytest.raises(ValueError, match="total_runtime"):
        MockWorkload("bad", total_runtime=-1, checkpoint_cost=0, resume_cost=0)


def test_mock_workload_negative_checkpoint_cost_raises() -> None:
    """Negative checkpoint_cost must raise ValueError."""
    with pytest.raises(ValueError, match="checkpoint_cost"):
        MockWorkload("bad", total_runtime=1, checkpoint_cost=-1, resume_cost=0)


def test_mock_workload_negative_resume_cost_raises() -> None:
    """Negative resume_cost must raise ValueError."""
    with pytest.raises(ValueError, match="resume_cost"):
        MockWorkload("bad", total_runtime=1, checkpoint_cost=0, resume_cost=-1)


# --- Helpers ---

def _make_scheduler(tmp_path: Path, credit_budget: int = 10000) -> Scheduler:
    """Create a scheduler with tmp_path for audit and checkpoints."""
    return Scheduler(
        audit_log=AuditLog(tmp_path / "audit.log"),
        checkpoint_dir=tmp_path / "checkpoints",
        credit_budget=credit_budget,
    )
