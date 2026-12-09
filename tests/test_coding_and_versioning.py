from __future__ import annotations

import pytest

from mcpeanut.coding import CodingEngine, TaskStateStore
from mcpeanut.coding.models import PatchRecord, TaskStatus
from mcpeanut.orchestration.direct_resolver import resolve_direct
from mcpeanut.tools import ToolDefinition
from mcpeanut.validation import compute_unified_diff
from mcpeanut.versioning import VersionStore


def test_coding_engine_snapshots_step_files_with_slotted_task_state(tmp_path):
    """Regression lock: TaskState uses slots=True, so attaching _version_ids
    dynamically in CodingEngine.run() previously raised AttributeError."""
    workspace = tmp_path / "repo"
    workspace.mkdir()
    target = workspace / "app.py"
    target.write_text("x = 1\n", encoding="utf-8")

    db_path = tmp_path / "coding.db"
    versions_dir = tmp_path / ".versions"
    state_store = TaskStateStore(db_path)
    version_store = VersionStore(versions_dir)

    class MutatingPatchHandler:
        def apply(self, task_state, step):
            (workspace / step.files[0]).write_text("x = 2\n", encoding="utf-8")
            return PatchRecord(
                patch_id=f"p_{step.step_id}",
                path=step.files[0],
                diff=compute_unified_diff("x = 1\n", "x = 2\n", path=step.files[0]),
                step_id=step.step_id,
                applied_at=1.0,
            )

    try:
        engine = CodingEngine(
            state_store=state_store,
            patch_handler=MutatingPatchHandler(),
            store=version_store,
        )
        task = engine.start_task("Fix app.py", workspace=str(workspace))
        result = engine.run(task.task_id)

        assert result.status == TaskStatus.COMPLETED
        assert len(result._version_ids) == 1
        assert target.read_text(encoding="utf-8") == "x = 2\n"

        version_store.restore_snapshot(
            result._version_ids[0]["version_id"],
            file_paths=["app.py"],
            project_root=workspace,
        )
        assert target.read_text(encoding="utf-8") == "x = 1\n"
    finally:
        state_store.close()


def test_version_store_unchanged_snapshot_returns_head_without_error(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "a.py").write_text("a = 1\n", encoding="utf-8")

    store = VersionStore(tmp_path / ".versions")
    first = store.save_snapshot(["a.py"], "initial", project_root=workspace)
    second = store.save_snapshot(["a.py"], "no-op", project_root=workspace)

    assert first == second


def test_version_store_rejects_path_traversal(tmp_path):
    store = VersionStore(tmp_path / ".versions")
    with pytest.raises(ValueError):
        store.save_snapshot(["../outside.py"], "bad", project_root=tmp_path)


def test_direct_resolver_ignores_multiprompt_and_substring_mentions():
    tools = [
        ToolDefinition(name="fetch", description="fetch", input_schema={}),
        ToolDefinition(name="send", description="send", input_schema={}),
    ]
    assert resolve_direct("fetch and send", tools) is None
    assert resolve_direct("do old and flaky things", tools) is None
    call = resolve_direct("fetch", tools)
    assert call is not None and call.name == "fetch"
