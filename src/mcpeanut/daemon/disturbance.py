"""Disturbance detection service (Phase E): watcher/scheduler callbacks.

Extracted from ``McPeanutDaemon`` so the re-validation logic is
unit-testable without a running daemon, and so the two callbacks
(watcher ``on_change``, scheduler sweep) share one implementation
instead of two drifting copies.

Fixes vs. the original inline callbacks:

- File-change matching now compares *resolved* paths (the watcher
  emits absolute resolved paths; patch paths are workspace-relative,
  so the old ``patch.path == path`` equality never matched).
- Task enumeration uses the store's public ``list_tasks()`` (the old
  ``_list_task_ids`` queried a nonexistent ``patches`` table and
  silently returned ``[]``).
- The periodic sweep only re-validates ``FAILED``/``IN_PROGRESS``
  tasks not updated within the threshold, using ``TaskStatus``
  constants (the old code compared against the literal
  ``"COMPLETED"``, which never equals the stored ``"completed"``,
  so every task was re-alerted on every sweep).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Optional, Protocol, Sequence

from peanut_logging import get_logger

from mcpeanut.coding.models import TaskState, TaskStatus
from mcpeanut.validation import DiffValidationResult, ValidationReport, validate_task
from mcpeanut.versioning import VersionStore

_logger = get_logger("daemon.disturbance")

_SWEEP_STATUSES = frozenset({TaskStatus.FAILED, TaskStatus.IN_PROGRESS})


class TaskStoreLike(Protocol):
    """The slice of TaskStateStore the disturbance service needs."""

    def list_tasks(self) -> list[str]: ...

    def load_task(self, task_id: str) -> Optional[TaskState]: ...


class AlerterLike(Protocol):
    def report_validation_result(
        self, *, task_id: str, result: DiffValidationResult
    ) -> None: ...


def path_matches(patch_path: str, changed_path: str, workspace: str) -> bool:
    """True if a changed (absolute) path refers to *patch_path*.

    Patch paths are recorded relative to the task workspace, while
    the watcher reports resolved absolute paths. Compare resolved
    workspace-joined paths, with a suffix fallback for workspaces
    that moved after the patch was recorded.
    """
    changed = Path(changed_path)
    patch = Path(patch_path)

    candidates = [patch] if patch.is_absolute() else [Path(workspace) / patch]
    changed_resolved = os.path.normcase(str(changed.resolve()))
    for candidate in candidates:
        if os.path.normcase(str(candidate.resolve())) == changed_resolved:
            return True

    # Suffix fallback: ".../src/a.py" ends with patch parts ("src", "a.py").
    changed_parts = changed.parts
    patch_parts = patch.parts
    return (
        len(patch_parts) <= len(changed_parts)
        and tuple(p.lower() for p in changed_parts[-len(patch_parts):])
        == tuple(p.lower() for p in patch_parts)
    )


class DisturbanceService:
    """Re-validates tasks touched by file changes or stale failures."""

    def __init__(
        self,
        task_store: TaskStoreLike,
        version_store: VersionStore,
        alerter: AlerterLike,
        *,
        validate_fn: Callable[..., Sequence[DiffValidationResult]] = validate_task,
        max_sweep_attempts: int = 3,
    ) -> None:
        self._task_store = task_store
        self._version_store = version_store
        self._alerter = alerter
        self._validate = validate_fn
        self._max_sweep_attempts = max(1, max_sweep_attempts)
        self._sweep_counts: dict[str, int] = {}
        self._sweep_exhausted: set[str] = set()

    # --------------------------------------------------------------
    # Watcher entry point
    # --------------------------------------------------------------

    def on_file_changed(self, path: str) -> None:
        """Re-validate every task with a patch touching *path*."""
        _logger.info(
            "file changed in watched path",
            extra={"event": "file_changed", "path": path},
        )
        for task in self._affected_tasks(path):
            self.revalidate_task(task)

    def _affected_tasks(self, changed_path: str) -> list[TaskState]:
        affected: list[TaskState] = []
        for task_id in self._task_store.list_tasks():
            task = self._task_store.load_task(task_id)
            if task is None:
                continue
            if any(
                path_matches(patch.path, changed_path, task.workspace)
                for patch in task.patches
            ):
                affected.append(task)
        return affected

    # --------------------------------------------------------------
    # Scheduler entry point
    # --------------------------------------------------------------

    def sweep(
        self, *, older_than_seconds: float, now: Optional[float] = None
    ) -> list[ValidationReport]:
        """Re-validate stale FAILED/IN_PROGRESS tasks.

        A task is eligible when its status is in ``_SWEEP_STATUSES``
        and it has not been updated within *older_than_seconds*.
        Repeated sweeps are bounded per task: after
        ``max_sweep_attempts`` failing re-validations the task is
        escalated once and skipped on later sweeps instead of
        re-alerting forever.

        Returns the reports produced (for observability/tests).
        """
        cutoff = (time.time() if now is None else now) - older_than_seconds
        reports: list[ValidationReport] = []
        for task_id in self._task_store.list_tasks():
            task = self._task_store.load_task(task_id)
            if task is None:
                continue
            if task.status not in _SWEEP_STATUSES:
                continue
            if task.updated_at >= cutoff:
                continue
            if task_id in self._sweep_exhausted:
                continue

            report = self.revalidate_task(task)
            reports.append(report)

            if report.all_matched:
                self._sweep_counts.pop(task_id, None)
                continue

            self._sweep_counts[task_id] = (
                self._sweep_counts.get(task_id, 0) + 1
            )
            if self._sweep_counts[task_id] >= self._max_sweep_attempts:
                self._sweep_exhausted.add(task_id)
                _logger.warning(
                    "sweep budget exhausted for task; escalating",
                    extra={
                        "event": "sweep_budget_exhausted",
                        "task_id": task_id,
                        "attempts": self._sweep_counts[task_id],
                    },
                )
        return reports

    # --------------------------------------------------------------
    # Shared core
    # --------------------------------------------------------------

    def revalidate_task(self, task: TaskState) -> ValidationReport:
        """Validate one task's patches and alert on any mismatch."""
        results = self._validate(
            task, store=self._version_store, workspace=task.workspace
        )
        report = ValidationReport(task_id=task.task_id, results=tuple(results))
        if not report.all_matched:
            for result in report.results:
                if not result.matched or not result.round_trip_ok:
                    self._alerter.report_validation_result(
                        task_id=task.task_id,
                        result=result,
                    )
        return report


__all__ = ["DisturbanceService", "TaskStoreLike", "AlerterLike", "path_matches"]
