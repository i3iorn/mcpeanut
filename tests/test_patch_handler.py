from __future__ import annotations

import pytest

from mcpeanut.agent.config import AgentConfig
from mcpeanut.coding import CodingEngine, TaskStateStore
from mcpeanut.coding.models import TaskStatus
from mcpeanut.daemon.patch_handler import McPeanutPatchHandler
from mcpeanut.validation import compute_unified_diff
from mcpeanut.versioning import VersionStore
from peanut_tools import ToolRegistry, ToolExecutor

from fakes import FakeMCP, FakeMessage, FakeProvider, text_result, tool_def


def _store_and_version(tmp_path):
    state_store = TaskStateStore(tmp_path / "coding.db")
    version_store = VersionStore(tmp_path / ".versions")
    return state_store, version_store


def test_patch_handler_returns_model_claimed_diff_not_disk_derived(tmp_path):
    """The claimed diff must come from the model, not from the post-run
    disk state — otherwise validation is circular and always passes."""

    workspace = tmp_path / "repo"
    workspace.mkdir()
    target = workspace / "app.py"
    target.write_text("x = 1\n", encoding="utf-8")

    state_store, version_store = _store_and_version(tmp_path)
    try:
        claimed = compute_unified_diff("x = 1\n", "x = 99\n", path="app.py")
        provider = FakeProvider(
            [
                FakeMessage(
                    content=(
                        '{"patches": [{"path": "app.py", "diff": '
                        + __import__("json").dumps(claimed)
                        + "}]}"
                    )
                )
            ]
        )
        registry = ToolRegistry([tool_def("edit_file")])
        mcp = FakeMCP(results={"edit_file": text_result("ok")})
        executor = ToolExecutor(mcp=mcp, registry=registry)
        handler = McPeanutPatchHandler(
            provider=provider,
            executor=executor,
            version_store=version_store,
            agent_config=AgentConfig(),
        )
        engine = CodingEngine(
            state_store=state_store,
            patch_handler=handler,
            store=version_store,
            max_repair_attempts=1,
        )
        task = engine.start_task("Fix app.py", workspace=str(workspace))
        result = engine.run(task.task_id)

        assert result.status == TaskStatus.FAILED
        # The model claimed x=99; actual file was never changed, so the
        # claim did not match the applied result (non-circular check).
        assert result.patches
        assert "x = 99" in result.patches[0].diff
        assert target.read_text(encoding="utf-8") == "x = 1\n"
    finally:
        state_store.close()


def test_patch_handler_supports_multi_file_claims(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    state_store, version_store = _store_and_version(tmp_path)
    try:
        provider = FakeProvider(
            [
                FakeMessage(
                    content='{"patches": ['
                    '{"path": "a.py", "diff": "--- a/a.py\\n+++ b/a.py\\n@@ -1 +1 @@\\n-x\\n+y\\n"},'
                    '{"path": "b.py", "diff": "--- a/b.py\\n+++ b/b.py\\n@@ -1 +1 @@\\n-p\\n+q\\n"}'
                    "]}"
                )
            ]
        )
        registry = ToolRegistry([tool_def("edit_file")])
        mcp = FakeMCP(results={"edit_file": text_result("ok")})
        executor = ToolExecutor(mcp=mcp, registry=registry)
        handler = McPeanutPatchHandler(
            provider=provider,
            executor=executor,
            version_store=version_store,
        )

        from mcpeanut.coding.models import PlanStep, TaskRequirements

        from mcpeanut.coding.models import TaskState

        task = TaskState(
            task_id="t1",
            request="touch two files",
            workspace=str(workspace),
            requirements=TaskRequirements(desired_outcome="touch two files", scope="repo"),
            status=TaskStatus.IN_PROGRESS,
        )
        step = PlanStep(
            step_id="s1",
            description="touch a and b",
            files=["a.py", "b.py"],
        )
        records = handler.apply(task, step)
        assert len(records) == 2
        assert {record.path for record in records} == {"a.py", "b.py"}
        assert all(record.diff.startswith("---") for record in records)
    finally:
        state_store.close()


def test_patch_handler_rejects_unparseable_claim(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    state_store, version_store = _store_and_version(tmp_path)
    try:
        provider = FakeProvider([FakeMessage(content="I changed app.py")])
        registry = ToolRegistry([tool_def("edit_file")])
        mcp = FakeMCP(results={"edit_file": text_result("ok")})
        executor = ToolExecutor(mcp=mcp, registry=registry)
        handler = McPeanutPatchHandler(
            provider=provider,
            executor=executor,
            version_store=version_store,
        )

        from mcpeanut.coding.models import PlanStep, TaskRequirements, TaskState
        from mcpeanut.coding.engine import PatchError

        task = TaskState(
            task_id="t1",
            request="touch app.py",
            workspace=str(workspace),
            requirements=TaskRequirements(desired_outcome="touch app.py", scope="repo"),
            status=TaskStatus.IN_PROGRESS,
        )
        step = PlanStep(
            step_id="s1",
            description="touch app.py",
            files=["app.py"],
        )
        with pytest.raises(PatchError):
            handler.apply(task, step)
    finally:
        state_store.close()


def test_patch_handler_accepts_list_and_mapping_claims_with_prose(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    state_store, version_store = _store_and_version(tmp_path)
    try:
        diff = compute_unified_diff("x = 1\n", "x = 2\n", path="app.py")
        provider = FakeProvider(
            [
                FakeMessage(
                    content=(
                        "Done, here is the claim:\n```json\n"
                        + __import__("json").dumps([{"path": "app.py", "diff": diff}])
                        + "\n```"
                    )
                )
            ]
        )
        registry = ToolRegistry([tool_def("edit_file")])
        mcp = FakeMCP(results={"edit_file": text_result("ok")})
        handler = McPeanutPatchHandler(
            provider=provider,
            executor=ToolExecutor(mcp=mcp, registry=registry),
            version_store=version_store,
        )

        from mcpeanut.coding.models import PlanStep, TaskRequirements, TaskState

        task = TaskState(
            task_id="t1",
            request="touch app.py",
            workspace=str(workspace),
            requirements=TaskRequirements(
                desired_outcome="touch app.py", scope="repo"
            ),
            status=TaskStatus.IN_PROGRESS,
        )
        step = PlanStep(
            step_id="s1", description="touch app.py", files=["app.py"]
        )
        records = handler.apply(task, step)
        assert len(records) == 1
        assert records[0].diff == diff
    finally:
        state_store.close()
