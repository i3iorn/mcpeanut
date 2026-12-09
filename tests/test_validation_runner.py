"""Tests for the ValidationRunner that executes DiffValidationCheck."""

from __future__ import annotations

from mcpeanut.coding import TaskStateStore
from mcpeanut.coding.models import (
    PatchRecord,
    TaskRequirements,
    TaskState,
    TaskStatus,
)
from mcpeanut.validation import (
    DiffValidationCheck,
    ValidationReport,
    compute_unified_diff,
    validate_task,
)
from mcpeanut.verification import (
    SubprocessCommandRunner,
    ValidationRunner,
    VerificationCheck,
)
from mcpeanut.versioning import VersionStore


def _make_matching_task(workspace: str, store: VersionStore) -> TaskState:
    target_path = f"{workspace}/a.py"
    import pathlib

    pathlib.Path(workspace).mkdir(parents=True, exist_ok=True)
    pathlib.Path(target_path).write_text("x = 1\n", encoding="utf-8")

    version_id = store.save_snapshot(["a.py"], "before", project_root=workspace)
    pathlib.Path(target_path).write_text("x = 2\n", encoding="utf-8")

    claimed = compute_unified_diff("x = 1\n", "x = 2\n", path="a.py")
    requirements = TaskRequirements(desired_outcome="x", scope="x")
    task = TaskState(
        task_id="task_match",
        request="r",
        workspace=workspace,
        requirements=requirements,
        status=TaskStatus.COMPLETED,
        patches=[
            PatchRecord(
                patch_id="p1",
                path="a.py",
                diff=claimed,
                step_id="step_1",
                applied_at=1.0,
            )
        ],
    )
    task._version_ids = [  # type: ignore[attr-defined]
        {"step_id": "step_1", "version_id": version_id, "files": ["a.py"]}
    ]
    return task


def _make_mismatch_task(workspace: str, store: VersionStore) -> TaskState:
    import pathlib

    pathlib.Path(workspace).mkdir(parents=True, exist_ok=True)
    target_path = f"{workspace}/a.py"
    pathlib.Path(target_path).write_text("x = 1\n", encoding="utf-8")

    version_id = store.save_snapshot(["a.py"], "before", project_root=workspace)
    pathlib.Path(target_path).write_text("x = 99\n", encoding="utf-8")

    claimed = compute_unified_diff("x = 1\n", "x = 2\n", path="a.py")
    requirements = TaskRequirements(desired_outcome="x", scope="x")
    task = TaskState(
        task_id="task_mismatch",
        request="r",
        workspace=workspace,
        requirements=requirements,
        status=TaskStatus.COMPLETED,
        patches=[
            PatchRecord(
                patch_id="p1",
                path="a.py",
                diff=claimed,
                step_id="step_1",
                applied_at=1.0,
            )
        ],
    )
    task._version_ids = [  # type: ignore[attr-defined]
        {"step_id": "step_1", "version_id": version_id, "files": ["a.py"]}
    ]
    return task


def test_validation_runner_passes_on_match(tmp_path):
    workspace = str(tmp_path / "repo")
    store = TaskStateStore(tmp_path / "coding.db")
    version_store = VersionStore(tmp_path / ".versions")
    try:
        task = _make_matching_task(workspace, version_store)
        store.save_task(task)

        runner = ValidationRunner(
            SubprocessCommandRunner(), store, version_store, workspace
        )
        check = DiffValidationCheck(
            name="dv",
            task_id="task_match",
            command=["mcpeanut", "validate", "task_match"],
        )
        result = runner.run(check)
        assert result.passed is True
        assert "all matched" in result.output
    finally:
        store.close()


def test_validation_runner_fails_on_mismatch(tmp_path):
    workspace = str(tmp_path / "repo")
    store = TaskStateStore(tmp_path / "coding.db")
    version_store = VersionStore(tmp_path / ".versions")
    try:
        task = _make_mismatch_task(workspace, version_store)
        store.save_task(task)

        runner = ValidationRunner(
            SubprocessCommandRunner(), store, version_store, workspace
        )
        check = DiffValidationCheck(
            name="dv",
            task_id="task_mismatch",
            command=["mcpeanut", "validate", "task_mismatch"],
        )
        result = runner.run(check)
        assert result.passed is False
        assert "mismatches found" in result.output
    finally:
        store.close()


def test_validation_runner_task_not_found(tmp_path):
    store = TaskStateStore(tmp_path / "coding.db")
    version_store = VersionStore(tmp_path / ".versions")
    try:
        runner = ValidationRunner(
            SubprocessCommandRunner(), store, version_store, "."
        )
        check = DiffValidationCheck(
            name="dv", task_id="missing", command=["mcpeanut", "validate", "missing"]
        )
        result = runner.run(check)
        assert result.passed is False
        assert "not found" in result.output
    finally:
        store.close()


def test_validation_runner_delegates_subprocess_checks(tmp_path):
    store = TaskStateStore(tmp_path / "coding.db")
    version_store = VersionStore(tmp_path / ".versions")
    try:
        runner = ValidationRunner(
            SubprocessCommandRunner(), store, version_store, "."
        )
        import sys

        check = VerificationCheck(
            name="py-version",
            command=[sys.executable, "-c", "print('ok')"],
        )
        result = runner.run(check)
        assert result.passed is True
        assert "ok" in result.output
    finally:
        store.close()


def test_validate_task_returns_report(tmp_path):
    workspace = str(tmp_path / "repo")
    store = VersionStore(tmp_path / ".versions")
    task = _make_matching_task(workspace, store)
    results = validate_task(task, store=store, workspace=workspace)
    report = ValidationReport(task_id="task_match", results=tuple(results))
    assert report.all_matched is True
    assert report.total == 1
    assert report.matched_count == 1
