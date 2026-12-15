from __future__ import annotations

import time

from mcpeanut.coding.models import TaskRequirements, TaskState, TaskStatus
from mcpeanut.daemon.disturbance import DisturbanceService
from mcpeanut.daemon.watcher import FileWatcher
from mcpeanut.validation import DiffValidationResult
from mcpeanut.versioning import VersionStore


def test_file_watcher_debounces_and_dispatches_off_poll_thread(tmp_path):
    target = tmp_path / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")

    received = []
    watcher = FileWatcher(
        paths=[str(tmp_path)],
        on_change=lambda path: received.append(path),
        poll_interval=0.05,
        debounce_seconds=0.1,
    )
    watcher.start()
    try:
        time.sleep(0.15)  # let seed settle
        for value in ("x = 2\n", "x = 3\n", "x = 4\n"):
            target.write_text(value, encoding="utf-8")
            time.sleep(0.02)

        deadline = time.time() + 2.0
        while not received and time.time() < deadline:
            time.sleep(0.05)
        time.sleep(0.25)
    finally:
        watcher.stop()

    assert received
    assert len(received) <= 2  # bursts collapse, not one callback per save
    assert all(path.endswith("a.py") for path in received)


class _Store:
    def __init__(self, task):
        self.task = task

    def list_tasks(self):
        return [self.task.task_id]

    def load_task(self, task_id):
        return self.task if task_id == self.task.task_id else None


class _Alerter:
    def __init__(self):
        self.reports = []

    def report_validation_result(self, *, task_id, result):
        self.reports.append((task_id, result))


def test_sweep_escalates_after_budget_and_stops_realerting(tmp_path):
    task = TaskState(
        task_id="t1",
        request="stale",
        workspace=str(tmp_path),
        requirements=TaskRequirements(desired_outcome="stale", scope="."),
        status=TaskStatus.FAILED,
        updated_at=0.0,
    )
    alerter = _Alerter()
    reports_calls = []

    def validate_fn(task, *, store, workspace):
        reports_calls.append(task.task_id)
        return [
            DiffValidationResult(
                patch_id="p1",
                step_id="s1",
                path="a.py",
                matched=False,
                actual_diff="",
                claimed_diff="+x",
                message="mismatch",
            )
        ]

    service = DisturbanceService(
        _Store(task),
        VersionStore(tmp_path / ".versions"),
        alerter,
        validate_fn=validate_fn,
        max_sweep_attempts=2,
    )

    first = service.sweep(older_than_seconds=300, now=1000.0)
    second = service.sweep(older_than_seconds=300, now=2000.0)
    third = service.sweep(older_than_seconds=300, now=3000.0)

    assert len(first) == 1
    assert len(second) == 1
    assert third == []
    assert len(reports_calls) == 2
