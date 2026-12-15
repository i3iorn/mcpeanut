"""End-to-end tests for the background daemon (Phase 4.4).

Starts a real McPeanutDaemon in-process, sends IPC requests, then
restarts it to confirm task state survives and incomplete tasks are
marked FAILED on recovery.

On Windows, ``McPeanutDaemon.start()`` installs signal handlers which
only work in the main thread, so ``signal.signal`` is monkeypatched to
a no-op for the duration of each test.
"""

from __future__ import annotations

import signal as _signal
import threading
import time

import pytest

from mcpeanut.coding import TaskStateStore
from mcpeanut.coding.models import (
    InvestigationFinding,
    TaskRequirements,
    TaskState,
    TaskStatus,
)
from mcpeanut.daemon import McPeanutDaemon
from mcpeanut.daemon.ipc import send_request
from mcpeanut.daemon.protocol import DaemonRequest

REQUEST_TIMEOUT = 5.0
STARTUP_TIMEOUT = 15.0


def _ipc(socket_path: str, cmd: str, *, task_id: str | None = None, args: dict | None = None):
    resp = send_request(
        DaemonRequest(
            cmd=cmd,
            task_id=task_id,
            workspace=".",
            args=args or {},
        ),
        socket_path,
        timeout=REQUEST_TIMEOUT,
    )
    return resp


def _wait_for_daemon(socket_path: str, timeout: float = STARTUP_TIMEOUT) -> None:
    deadline = time.time() + timeout
    last_err: str | None = None
    while time.time() < deadline:
        try:
            resp = _ipc(socket_path, "ping")
            if resp.ok:
                return
        except Exception as exc:  # daemon not up yet
            last_err = str(exc)
        time.sleep(0.1)
    raise AssertionError(f"daemon did not become reachable: {last_err}")


def _wait_for_status(socket_path: str, task_id: str, want: str | None = None, timeout: float = 10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = _ipc(socket_path, "task_status", task_id=task_id)
        if resp.ok:
            status = resp.result.get("status")
            if want is None:
                if status in ("completed", "failed"):
                    return resp.result
            elif status == want:
                return resp.result
        time.sleep(0.1)
    raise AssertionError(f"task {task_id} did not reach {want or 'a terminal state'!r}")


def _start_daemon_in_thread(daemon: McPeanutDaemon) -> threading.Thread:
    thread = threading.Thread(target=daemon.start, daemon=True)
    thread.start()
    return thread


@pytest.fixture
def no_signal_handlers(monkeypatch):
    """signal.signal only works in the main thread; no-op it for daemon threads."""
    monkeypatch.setattr(_signal, "signal", lambda *a, **k: None)


def test_daemon_run_task_list_get(tmp_path, no_signal_handlers):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "app.py").write_text("x = 1\n", encoding="utf-8")

    db_path = tmp_path / "coding.db"
    socket_path = str(tmp_path / "daemon.sock")
    pid_file = str(tmp_path / "daemon.pid")

    daemon = McPeanutDaemon(
        socket_path=socket_path,
        pid_file=pid_file,
        workspace=str(workspace),
        db_path=str(db_path),
        watch_paths=[],
    )

    thread = _start_daemon_in_thread(daemon)
    try:
        _wait_for_daemon(socket_path)

        # Run a task through IPC.
        resp = _ipc(
            socket_path,
            "run_task",
            args={"prompt": "Fix app.py", "workspace": str(workspace)},
        )
        assert resp.ok, resp.error
        task_id = resp.result["task_id"]

        # Wait for the engine to reach a terminal state (deterministic
        # plan, no LLM; NullPatchHandler validation may mark it failed).
        result = _wait_for_status(socket_path, task_id)
        assert result["status"] in ("completed", "failed")

        # task_get returns full detail.
        resp = _ipc(socket_path, "task_get", task_id=task_id)
        assert resp.ok
        assert resp.result["task_id"] == task_id
        assert resp.result["status"] in ("completed", "failed")
        assert resp.result["request"] == "Fix app.py"

        # task_list includes the task.
        resp = _ipc(socket_path, "task_list")
        assert resp.ok
        ids = [t["task_id"] for t in resp.result["tasks"]]
        assert task_id in ids
    finally:
        daemon.stop()
        thread.join(timeout=5.0)


def test_daemon_crash_recovery_resumes_incomplete_task(tmp_path, no_signal_handlers):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "app.py").write_text("x = 1\n", encoding="utf-8")

    db_path = tmp_path / "coding.db"
    socket_path = str(tmp_path / "daemon2.sock")
    pid_file = str(tmp_path / "daemon2.pid")

    # First daemon: create an IN_PROGRESS task directly in the store,
    # then stop without completing it.
    daemon1 = McPeanutDaemon(
        socket_path=socket_path,
        pid_file=pid_file,
        workspace=str(workspace),
        db_path=str(db_path),
        watch_paths=[],
    )
    thread1 = _start_daemon_in_thread(daemon1)
    try:
        _wait_for_daemon(socket_path)

        store = TaskStateStore(db_path)
        try:
            now = time.time()
            task = TaskState(
                task_id="task_interrupted",
                request="never finished",
                workspace=str(workspace),
                requirements=TaskRequirements(
                    desired_outcome="never finished",
                    scope=str(workspace),
                ),
                status=TaskStatus.IN_PROGRESS,
                created_at=now,
                updated_at=now,
            )
            task.findings.append(
                InvestigationFinding(
                    file_path="app.py",
                    symbol="main",
                    detail="in progress when daemon stopped",
                )
            )
            store.create_task(task)
        finally:
            store.close()
    finally:
        daemon1.stop()
        thread1.join(timeout=5.0)

    # Second daemon with the same db: crash recovery should re-queue
    # the IN_PROGRESS task, resume it from its checkpoint, and reach a
    # terminal state.
    daemon2 = McPeanutDaemon(
        socket_path=socket_path,
        pid_file=pid_file,
        workspace=str(workspace),
        db_path=str(db_path),
        watch_paths=[],
    )
    thread2 = _start_daemon_in_thread(daemon2)
    try:
        _wait_for_daemon(socket_path)

        result = _wait_for_status(socket_path, "task_interrupted")
        assert result["status"] in ("completed", "failed"), result
        resp = _ipc(socket_path, "task_get", task_id="task_interrupted")
        assert resp.ok, resp.error
        result = resp.result
        findings = result.get("findings", [])
        assert any(
            "resuming from saved checkpoint" in f.get("detail", "")
            for f in findings
        ), findings
    finally:
        daemon2.stop()
        thread2.join(timeout=5.0)
