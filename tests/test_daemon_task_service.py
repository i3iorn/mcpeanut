"""TaskService direct tests (handler extraction from McPeanutDaemon)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from mcpeanut.coding import CodingEngine, NullPatchHandler, TaskStateStore
from mcpeanut.daemon.protocol import DaemonRequest
from mcpeanut.daemon.task_service import TaskService
from mcpeanut.versioning import VersionStore


def _service(tmp_path):
    store = TaskStateStore(tmp_path / "coding.db")
    versions = VersionStore(tmp_path / ".versions")
    engine = CodingEngine(
        state_store=store, patch_handler=NullPatchHandler(), store=versions
    )
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-task")
    service = TaskService(
        task_store=store,
        version_store=versions,
        engine=engine,
        executor=executor,
        default_workspace=str(tmp_path),
    )
    return store, service, executor


def _wait_terminal(service, task_id, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        result = service.handle_task_status(
            DaemonRequest(cmd="task_status", task_id=task_id)
        )
        if result.get("status") in ("completed", "failed"):
            return result
        time.sleep(0.1)
    raise AssertionError(f"task {task_id} did not reach a terminal state")


def test_run_task_lifecycle(tmp_path):
    store, service, executor = _service(tmp_path)
    try:
        result = service.handle_run_task(
            DaemonRequest(cmd="run_task", args={"prompt": "fix the bug"})
        )
        assert result["status"] == "created"
        task_id = result["task_id"]

        final = _wait_terminal(service, task_id)
        assert final["status"] == "completed"

        listing = service.handle_task_list(DaemonRequest(cmd="task_list"))
        assert [t["task_id"] for t in listing["tasks"]] == [task_id]

        detail = service.handle_task_get(
            DaemonRequest(cmd="task_get", task_id=task_id)
        )
        assert detail["task_id"] == task_id
        assert detail["request"] == "fix the bug"
        assert "validations" in detail
    finally:
        executor.shutdown(wait=True)
        store.close()


def test_handler_validation_errors(tmp_path):
    store, service, executor = _service(tmp_path)
    try:
        assert service.handle_run_task(
            DaemonRequest(cmd="run_task", args={})
        ) == {"error": "prompt is required"}
        assert service.handle_task_status(
            DaemonRequest(cmd="task_status", task_id="nope")
        ) == {"error": "task 'nope' not found"}
        assert service.handle_task_status(
            DaemonRequest(cmd="task_status")
        ) == {"error": "task_id is required"}
        assert service.handle_validate_task(
            DaemonRequest(cmd="validate_task", task_id="nope")
        ) == {"error": "task 'nope' not found"}
    finally:
        executor.shutdown(wait=True)
        store.close()
