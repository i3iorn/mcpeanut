"""TaskService: IPC task handlers extracted from McPeanutDaemon.

Owns the task-command surface (run/validate/status/list/get), the
worker submission for run_task, and in-flight future tracking.
The daemon keeps lifecycle, dispatch, watcher/scheduler wiring,
and ping/status/watch handlers.

Constructed by the daemon in ``_open_services`` with concrete
singletons; until then the daemon's delegate handlers answer
"daemon services not initialized", preserving prior behaviour.
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor

from peanut_logging import get_logger

from mcpeanut.coding import CodingEngine, TaskStateStore, extract_requirements
from mcpeanut.coding.models import TaskState, TaskStatus
from mcpeanut.daemon.protocol import DaemonRequest
from mcpeanut.validation import ValidationReport, validate_task
from mcpeanut.versioning import VersionStore

_logger = get_logger("daemon.task_service")


class TaskService:
    """Handles every task-related IPC command against live singletons."""

    def __init__(
        self,
        *,
        task_store: TaskStateStore,
        version_store: VersionStore,
        engine: CodingEngine,
        executor: ThreadPoolExecutor,
        default_workspace: str,
    ) -> None:
        self._task_store = task_store
        self._version_store = version_store
        self._engine = engine
        self._executor = executor
        self._default_workspace = default_workspace
        self._task_futures: dict[str, Future] = {}
        self._futures_lock = threading.Lock()

    # --------------------------------------------------------------
    # run_task (async submission) + worker
    # --------------------------------------------------------------

    def handle_run_task(self, request: DaemonRequest) -> dict:
        args = request.args or {}
        prompt = args.get("prompt", "")
        if not prompt:
            return {"error": "prompt is required"}

        workspace = args.get("workspace", self._default_workspace)
        task_id = f"task_{uuid.uuid4().hex[:12]}"
        now = time.time()
        task = TaskState(
            task_id=task_id,
            request=prompt,
            workspace=workspace,
            requirements=extract_requirements(prompt),
            status=TaskStatus.CREATED,
            created_at=now,
            updated_at=now,
        )
        self._task_store.create_task(task)

        # Submit to the worker pool; returns immediately.
        future = self._executor.submit(
            self._run_task_async, task_id, prompt, workspace
        )
        with self._futures_lock:
            self._task_futures[task_id] = future

        return {
            "task_id": task_id,
            "status": TaskStatus.CREATED,
            "workspace": workspace,
            "created_at": now,
            "updated_at": now,
            "patch_count": 0,
            "finding_count": 0,
        }

    def resume_task(self, task_id: str) -> bool:
        """Re-submit a non-terminal persisted task to the worker pool.

        Used by daemon startup recovery: the task resumes from its
        persisted step checkpoint instead of being discarded as FAILED.
        Returns False when the task is missing, terminal, or already
        has an in-flight future.
        """

        with self._futures_lock:
            if task_id in self._task_futures:
                return False

        task = self._task_store.load_task(task_id)
        if task is None or task.status in (
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
        ):
            return False

        future = self._executor.submit(
            self._run_task_async, task_id, task.request, task.workspace
        )
        with self._futures_lock:
            self._task_futures[task_id] = future
        _logger.info(
            "task resumed",
            extra={"event": "task_resumed", "task_id": task_id},
        )
        return True

    def _run_task_async(self, task_id: str, prompt: str, workspace: str) -> None:
        """Worker: run engine.run(task_id) in the pool and track completion."""
        try:
            final_state = self._engine.run(task_id)
            _logger.info(
                "task completed",
                extra={
                    "event": "task_completed",
                    "task_id": task_id,
                    "status": final_state.status,
                },
            )
        except Exception as exc:  # noqa: BLE001
            _logger.exception(
                "task execution failed",
                extra={
                    "event": "task_execution_error",
                    "task_id": task_id,
                    "error": str(exc),
                },
            )
            # Mark the task FAILED if it isn't already terminal.
            task = self._task_store.load_task(task_id)
            if task is not None and task.status not in (
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
            ):
                task.status = TaskStatus.FAILED
                task.updated_at = time.time()
                self._task_store.save_task(task)
        finally:
            with self._futures_lock:
                self._task_futures.pop(task_id, None)

    # --------------------------------------------------------------
    # validate / status / list / get
    # --------------------------------------------------------------

    def handle_validate_task(self, request: DaemonRequest) -> dict:
        args = request.args or {}
        task_id = request.task_id or args.get("task_id")
        if not task_id:
            return {"error": "task_id is required"}

        task = self._task_store.load_task(task_id)
        if task is None:
            return {"error": f"task {task_id!r} not found"}

        results = validate_task(
            task,
            store=self._version_store,
            workspace=task.workspace,
        )
        report = ValidationReport(
            task_id=task.task_id, results=tuple(results)
        )

        return {
            "task_id": task.task_id,
            "total": report.total,
            "matched_count": report.matched_count,
            "failed_count": report.failed_count,
            "all_matched": report.all_matched,
            "summary": report.summary(),
            "results": [
                {
                    "patch_id": r.patch_id,
                    "step_id": r.step_id,
                    "path": r.path,
                    "matched": r.matched,
                    "round_trip_ok": r.round_trip_ok,
                    "message": r.message,
                    "actual_diff": r.actual_diff,
                    "claimed_diff": r.claimed_diff,
                }
                for r in report.results
            ],
        }

    def handle_task_status(self, request: DaemonRequest) -> dict:
        args = request.args or {}
        task_id = request.task_id or args.get("task_id")
        if not task_id:
            return {"error": "task_id is required"}

        task = self._task_store.load_task(task_id)
        if task is None:
            return {"error": f"task {task_id!r} not found"}

        return {
            "task_id": task.task_id,
            "status": task.status,
            "workspace": task.workspace,
            "request": task.request,
            "created_at": task.created_at,
            "updated_at": task.updated_at,
            "patch_count": len(task.patches),
            "finding_count": len(task.findings),
        }

    def handle_task_list(self, request: DaemonRequest) -> dict:
        tasks = []
        for task_id in self._task_store.list_tasks():
            task = self._task_store.load_task(task_id)
            if task is not None:
                tasks.append(
                    {
                        "task_id": task.task_id,
                        "status": task.status,
                        "workspace": task.workspace,
                        "request": task.request,
                        "updated_at": task.updated_at,
                        "patch_count": len(task.patches),
                        "finding_count": len(task.findings),
                    }
                )
        return {"tasks": tasks}

    def handle_task_get(self, request: DaemonRequest) -> dict:
        args = request.args or {}
        task_id = request.task_id or args.get("task_id")
        if not task_id:
            return {"error": "task_id is required"}

        task = self._task_store.load_task(task_id)
        if task is None:
            return {"error": f"task {task_id!r} not found"}

        return {
            "task_id": task.task_id,
            "status": task.status,
            "workspace": task.workspace,
            "request": task.request,
            "created_at": task.created_at,
            "updated_at": task.updated_at,
            "steps": [
                {
                    "step_id": s.step_id,
                    "description": s.description,
                    "files": list(s.files),
                }
                for s in task.steps
            ],
            "patches": [
                {
                    "patch_id": p.patch_id,
                    "path": p.path,
                    "step_id": p.step_id,
                    "applied_at": p.applied_at,
                }
                for p in task.patches
            ],
            "findings": [
                {
                    "file_path": f.file_path,
                    "symbol": f.symbol,
                    "detail": f.detail,
                }
                for f in task.findings
            ],
            "validations": [
                {
                    "patch_id": v.patch_id,
                    "step_id": v.step_id,
                    "path": v.path,
                    "matched": v.matched,
                    "round_trip_ok": v.round_trip_ok,
                    "message": v.message,
                }
                for v in self._task_store.load_validations(task_id)
            ],
        }
