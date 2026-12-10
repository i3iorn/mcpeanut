"""Phase E: DisturbanceService watcher/scheduler logic.

Pins the three fixes over the old inline daemon callbacks:
resolved-vs-relative path matching, public list_tasks() enumeration,
and sweep eligibility by TaskStatus constant + age threshold.
"""

from __future__ import annotations

from mcpeanut.coding.models import (
    PatchRecord,
    PlanStep,
    TaskRequirements,
    TaskState,
    TaskStatus,
)
from mcpeanut.coding.state import TaskStateStore
from mcpeanut.daemon.disturbance import DisturbanceService, path_matches
from mcpeanut.validation import DiffValidationResult


def _make_task(
    task_id: str,
    workspace: str,
    *,
    status: str = TaskStatus.FAILED,
    updated_at: float = 0.0,
    patch_paths: tuple[str, ...] = ("src/a.py",),
) -> TaskState:
    return TaskState(
        task_id=task_id,
        request="do it",
        workspace=workspace,
        requirements=TaskRequirements(desired_outcome="done", scope="repo"),
        status=status,
        steps=[PlanStep(step_id="s1", description="step")],
        patches=[
            PatchRecord(
                patch_id=f"p-{task_id}-{i}",
                path=p,
                diff="@@ -1 +1 @@\n-x\n+y\n",
                step_id="s1",
                applied_at=1.0,
            )
            for i, p in enumerate(patch_paths)
        ],
        created_at=updated_at,
        updated_at=updated_at,
    )


class RecordingAlerter:
    def __init__(self) -> None:
        self.alerts: list[tuple[str, str]] = []

    def report_validation_result(self, *, task_id: str, result) -> None:
        self.alerts.append((task_id, result.patch_id))


def _result(task, *, matched: bool) -> DiffValidationResult:
    patch = task.patches[0]
    return DiffValidationResult(
        patch_id=patch.patch_id,
        step_id=patch.step_id,
        path=patch.path,
        matched=matched,
        actual_diff="",
        claimed_diff=patch.diff,
        round_trip_ok=matched,
        message="mismatch" if not matched else "ok",
    )


def _service(tmp_path, tasks, *, matched: bool = False):
    store = TaskStateStore(tmp_path / "coding.db")
    for task in tasks:
        # save_task (not create_task) so steps/patches are persisted too.
        store.save_task(task)
    alerter = RecordingAlerter()
    validated: list[str] = []

    def fake_validate(task, *, store, workspace):
        validated.append(task.task_id)
        return [_result(task, matched=matched)]

    service = DisturbanceService(
        task_store=store,
        version_store=object(),  # fake_validate never touches it
        alerter=alerter,
        validate_fn=fake_validate,
    )
    return store, service, alerter, validated


def test_path_matches_absolute_changed_vs_relative_patch(tmp_path):
    workspace = tmp_path / "ws"
    changed = str((workspace / "src" / "a.py").resolve())
    assert path_matches("src/a.py", changed, str(workspace))
    assert not path_matches("src/b.py", changed, str(workspace))
    # Suffix fallback: workspace moved since the patch was recorded.
    assert path_matches("src/a.py", str(tmp_path / "elsewhere" / "src" / "a.py"), str(workspace))


def test_on_file_changed_revalidates_only_touching_tasks(tmp_path):
    ws = str(tmp_path / "ws")
    t1 = _make_task("t1", ws, patch_paths=("src/a.py",))
    t2 = _make_task("t2", ws, patch_paths=("src/b.py",))
    store, service, alerter, validated = _service(tmp_path, [t1, t2])
    try:
        changed = str((tmp_path / "ws" / "src" / "a.py").resolve())
        service.on_file_changed(changed)
        assert validated == ["t1"]
        assert alerter.alerts == [("t1", "p-t1-0")]

        validated.clear()
        alerter.alerts.clear()
        service.on_file_changed(str(tmp_path / "ws" / "src" / "zzz.py"))
        assert validated == []
        assert alerter.alerts == []
    finally:
        store.close()


def test_sweep_only_stale_failed_or_in_progress(tmp_path):
    ws = str(tmp_path / "ws")
    now = 100_000.0
    tasks = [
        _make_task("done-old", ws, status=TaskStatus.COMPLETED, updated_at=0.0),
        _make_task("pending-old", ws, status=TaskStatus.PENDING, updated_at=0.0),
        _make_task("failed-fresh", ws, status=TaskStatus.FAILED, updated_at=now - 10),
        _make_task("failed-stale", ws, status=TaskStatus.FAILED, updated_at=now - 10_000),
        _make_task("running-stale", ws, status=TaskStatus.IN_PROGRESS, updated_at=now - 10_000),
    ]
    store, service, alerter, validated = _service(tmp_path, tasks)
    try:
        reports = service.sweep(older_than_seconds=300, now=now)
        assert sorted(validated) == ["failed-stale", "running-stale"]
        assert len(reports) == 2
        assert sorted(t for t, _ in alerter.alerts) == ["failed-stale", "running-stale"]
    finally:
        store.close()


def test_sweep_matched_results_do_not_alert(tmp_path):
    ws = str(tmp_path / "ws")
    task = _make_task(
        "failed-stale", ws, status=TaskStatus.FAILED, updated_at=0.0
    )
    store, service, alerter, validated = _service(tmp_path, [task], matched=True)
    try:
        reports = service.sweep(older_than_seconds=300, now=100_000.0)
        assert validated == ["failed-stale"]
        assert reports[0].all_matched
        assert alerter.alerts == []
    finally:
        store.close()
