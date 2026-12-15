"""Tests for the coding engine's validate-and-repair loop."""

from __future__ import annotations

from mcpeanut.coding import CodingEngine, TaskStateStore
from mcpeanut.coding.models import (
    PatchRecord,
    PlanStep,
    TaskRequirements,
    TaskState,
    TaskStatus,
)
from mcpeanut.validation import compute_unified_diff, validate_patch
from mcpeanut.versioning import VersionStore


def _make_task(workspace: str) -> TaskState:
    requirements = TaskRequirements(desired_outcome="x", scope="x")
    return TaskState(
        task_id="task_1",
        request="r",
        workspace=workspace,
        requirements=requirements,
        status=TaskStatus.COMPLETED,
    )


def test_repair_first_attempt_matches_no_retry(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    target = workspace / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")

    store = TaskStateStore(tmp_path / "coding.db")
    version_store = VersionStore(tmp_path / ".versions")
    version_id = version_store.save_snapshot(["a.py"], "before", project_root=workspace)

    correct = compute_unified_diff("x = 1\n", "x = 2\n", path="a.py")

    class Handler:
        def apply(self, task_state, step):
            target.write_text("x = 2\n", encoding="utf-8")
            return PatchRecord(
                patch_id="p1",
                path="a.py",
                diff=correct,
                step_id="step_1",
                applied_at=1.0,
            )

    engine = CodingEngine(
        state_store=store,
        patch_handler=Handler(),
        store=version_store,
        max_repair_attempts=3,
    )
    step = PlanStep(step_id="step_1", description="d", files=["a.py"])
    task = _make_task(str(workspace))

    [(patch, result)] = engine._apply_step_with_repair(task, step, version_id)

    assert result is not None
    assert result.matched is True
    assert result.round_trip_ok is True
    assert patch is not None
    assert target.read_text(encoding="utf-8") == "x = 2\n"
    store.close()


def test_repair_rollbacks_and_retries_until_match(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    target = workspace / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")

    store = TaskStateStore(tmp_path / "coding.db")
    version_store = VersionStore(tmp_path / ".versions")
    version_id = version_store.save_snapshot(["a.py"], "before", project_root=workspace)

    correct = compute_unified_diff("x = 1\n", "x = 2\n", path="a.py")
    calls = 0

    class Handler:
        def apply(self, task_state, step):
            nonlocal calls
            calls += 1
            if calls == 1:
                # first attempt: wrong change
                target.write_text("x = 9\n", encoding="utf-8")
                return PatchRecord(
                    patch_id="p_wrong",
                    path="a.py",
                    diff="+x = 9\n",
                    step_id="step_1",
                    applied_at=1.0,
                )
            # retry: correct change
            target.write_text("x = 2\n", encoding="utf-8")
            return PatchRecord(
                patch_id="p_right",
                path="a.py",
                diff=correct,
                step_id="step_1",
                applied_at=1.0,
            )

    engine = CodingEngine(
        state_store=store,
        patch_handler=Handler(),
        store=version_store,
        max_repair_attempts=3,
    )
    step = PlanStep(step_id="step_1", description="d", files=["a.py"])
    task = _make_task(str(workspace))

    [(patch, result)] = engine._apply_step_with_repair(task, step, version_id)

    assert result is not None
    assert result.matched is True
    assert result.round_trip_ok is True
    assert target.read_text(encoding="utf-8") == "x = 2\n"
    assert calls == 2  # wrong then right
    store.close()


def test_repair_deterministic_mismatch_breaks_early(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    target = workspace / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")

    store = TaskStateStore(tmp_path / "coding.db")
    version_store = VersionStore(tmp_path / ".versions")
    version_id = version_store.save_snapshot(["a.py"], "before", project_root=workspace)

    calls = 0

    class Handler:
        def apply(self, task_state, step):
            nonlocal calls
            calls += 1
            target.write_text("x = 9\n", encoding="utf-8")
            return PatchRecord(
                patch_id="p",
                path="a.py",
                diff="+x = 9\n",
                step_id="step_1",
                applied_at=1.0,
            )

    engine = CodingEngine(
        state_store=store,
        patch_handler=Handler(),
        store=version_store,
        max_repair_attempts=3,
    )
    step = PlanStep(step_id="step_1", description="d", files=["a.py"])
    task = _make_task(str(workspace))

    [(patch, result)] = engine._apply_step_with_repair(task, step, version_id)

    assert result is not None
    assert result.matched is False
    # attempt 1, attempt 2 (deterministic -> break), not attempt 3
    assert calls == 2
    store.close()


def test_repair_no_files_returns_handler_result(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()

    store = TaskStateStore(tmp_path / "coding.db")
    version_store = VersionStore(tmp_path / ".versions")

    class Handler:
        def apply(self, task_state, step):
            return PatchRecord(
                patch_id="p1",
                path="a.py",
                diff="note only",
                step_id="step_1",
                applied_at=1.0,
            )

    engine = CodingEngine(
        state_store=store, patch_handler=Handler(), store=version_store
    )
    step = PlanStep(step_id="step_1", description="d", files=[])
    task = _make_task(str(workspace))

    [(patch, result)] = engine._apply_step_with_repair(task, step, None)
    assert result is None
    assert patch is not None
    assert patch.diff == "note only"
    store.close()


def test_validate_patch_direct_mismatch():
    result = validate_patch(
        PatchRecord(
            patch_id="p1", path="a.py", diff="+x = 99\n", step_id="s1", applied_at=1.0
        ),
        original="x = 1\n",
        modified="x = 2\n",
        path="a.py",
    )
    assert result.matched is False
    assert result.round_trip_ok is False
    assert result.path == "a.py"
