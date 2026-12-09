"""Tests for the `mcpeanut validate` CLI subcommand."""

from __future__ import annotations

from mcpeanut.coding import TaskStateStore
from mcpeanut.coding.models import (
    PatchRecord,
    TaskRequirements,
    TaskState,
    TaskStatus,
)
from mcpeanut.cli.validate_command import run_validate_command
from mcpeanut.validation import compute_unified_diff
from mcpeanut.versioning import VersionStore


def _setup_matching_task(tmp_path, task_id):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    target = workspace / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")

    db = tmp_path / "coding.db"
    version_dir = tmp_path / ".versions"
    store = TaskStateStore(db)
    version_store = VersionStore(version_dir)
    version_id = version_store.save_snapshot(["a.py"], "before", project_root=workspace)
    target.write_text("x = 2\n", encoding="utf-8")

    claimed = compute_unified_diff("x = 1\n", "x = 2\n", path="a.py")
    requirements = TaskRequirements(desired_outcome="x", scope="x")
    task = TaskState(
        task_id=task_id,
        request="r",
        workspace=str(workspace),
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
    store.save_task(task)
    store.close()
    return str(workspace), str(db)


def _setup_mismatch_task(tmp_path, task_id):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    target = workspace / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")

    db = tmp_path / "coding.db"
    version_dir = tmp_path / ".versions"
    store = TaskStateStore(db)
    version_store = VersionStore(version_dir)
    version_id = version_store.save_snapshot(["a.py"], "before", project_root=workspace)
    target.write_text("x = 99\n", encoding="utf-8")

    claimed = compute_unified_diff("x = 1\n", "x = 2\n", path="a.py")
    requirements = TaskRequirements(desired_outcome="x", scope="x")
    task = TaskState(
        task_id=task_id,
        request="r",
        workspace=str(workspace),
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
    store.save_task(task)
    store.close()
    return str(workspace), str(db)


def test_validate_command_matching_exits_zero(tmp_path):
    workspace, db = _setup_matching_task(tmp_path, "task_ok")
    code = run_validate_command(
        ["task_ok", "--db", db, "--workspace", workspace, "--versions-dir", str(tmp_path / ".versions")]
    )
    assert code == 0


def test_validate_command_mismatch_exits_nonzero(tmp_path):
    workspace, db = _setup_mismatch_task(tmp_path, "task_bad")
    code = run_validate_command(
        ["task_bad", "--db", db, "--workspace", workspace, "--versions-dir", str(tmp_path / ".versions")]
    )
    assert code == 1


def test_validate_command_unknown_task_exits_nonzero(tmp_path):
    code = run_validate_command(["no-such-task", "--db", str(tmp_path / "db.sqlite")])
    assert code == 1


def test_validate_command_json(tmp_path):
    workspace, db = _setup_matching_task(tmp_path, "task_json")
    code = run_validate_command(
        ["task_json", "--db", db, "--workspace", workspace, "--versions-dir", str(tmp_path / ".versions"), "--json"]
    )
    assert code == 0
