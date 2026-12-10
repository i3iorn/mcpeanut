"""The mcpeanut background daemon process.

The daemon owns the persistent state (TaskStateStore, VersionStore),
runs coding tasks through the CodingEngine with full validation, and
serves IPC requests from the CLI client.  It is designed to run
continuously in the background, watching workspaces and surfacing
disturbances through JSONL logs and optional alerts.
"""

from __future__ import annotations

import atexit
import os
import signal
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

from mcpeanut.coding import (
    CodingEngine,
    NullPatchHandler,
    TaskStateStore,
    TaskStatus,
)
from mcpeanut.agent import AgentConfig
from mcpeanut.daemon.alerts import DEFAULT_NTFY_SERVER, DisturbanceAlerter
from mcpeanut.daemon.ipc import DaemonIPCServer, default_socket_path, send_request
from mcpeanut.daemon.patch_handler import build_patch_handler
from mcpeanut.daemon.scheduler import TaskScheduler
from mcpeanut.daemon.watcher import FileWatcher
from peanut_logging import get_logger
from peanut_mcp import MCPServerManager
from peanut_providers import ProviderError
from mcpeanut.validation import AccuracySuite, validate_task
from mcpeanut.versioning import VersionStore
from mcpeanut.config import load_server_configs, get_user_setting
from peanut_tools import ToolExecutor, ToolRegistry

_logger = get_logger(__name__)

DEFAULT_PID_FILE = os.path.join(
    os.environ.get("TEMP", r"C:\Windows\Temp")
    if sys.platform == "win32"
    else (os.environ.get("XDG_RUNTIME_DIR") or __import__("tempfile").gettempdir()),
    "mcpeanut_daemon.pid",
)


class McPeanutDaemon:
    """The background daemon process.

    Responsibilities:
      - Own CodingEngine + TaskStateStore + VersionStore as singletons
      - Serve IPC requests (run task, validate task, task status, ping)
      - Graceful shutdown on SIGTERM/SIGINT
      - PID file management to prevent multiple daemons
    """

    def __init__(
        self,
        *,
        socket_path: Optional[str] = None,
        pid_file: Optional[str] = None,
        workspace: str = ".",
        db_path: Optional[str] = None,
        versions_dir: Optional[str] = None,
        ntfy_topic: Optional[str] = None,
        ntfy_server: str = DEFAULT_NTFY_SERVER,
        watch_paths: Optional[list[str]] = None,
        poll_interval: float = 5.0,
        validation_interval: float = 300.0,
        max_workers: int = 2,
        servers_file: Optional[str] = None,
        server: Optional[str] = None,
        server_args: Optional[list[str]] = None,
        remote_servers: Optional[list[str]] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.socket_path = socket_path or default_socket_path()
        self.pid_file = pid_file or DEFAULT_PID_FILE
        self.workspace = workspace
        self.db_path = db_path or str(Path(workspace) / "mcpeanut_coding.db")
        self.versions_dir = versions_dir or str(
            Path(workspace) / ".mcpeanut_versions"
        )
        self.ntfy_topic = ntfy_topic
        self.ntfy_server = ntfy_server
        self.watch_paths = list(watch_paths or [])
        self.poll_interval = poll_interval
        self.validation_interval = validation_interval
        self.max_workers = max_workers
        self.servers_file = servers_file
        self.server = server
        self.server_args = list(server_args or [])
        self.remote_servers = list(remote_servers or [])
        self.provider = provider
        self.model = model

        self._server: Optional[DaemonIPCServer] = None
        self._server_thread: Optional[threading.Thread] = None
        self._watcher: Optional[FileWatcher] = None
        self._scheduler: Optional[TaskScheduler] = None
        self._alerter: Optional[DisturbanceAlerter] = None
        self._executor: Optional[ThreadPoolExecutor] = None
        self._mcp: Optional[object] = None
        self._stop = threading.Event()
        self._engine: Optional[CodingEngine] = None
        self._task_store: Optional[TaskStateStore] = None
        self._version_store: Optional[VersionStore] = None
        self._accuracy_suite: Optional[AccuracySuite] = None

        # Track in-flight task futures so we can report running status
        # and clean up on shutdown.
        self._task_futures: dict[str, Future] = {}
        self._futures_lock = threading.Lock()

        # Command dispatch table: cmd string -> handler method
        self._handlers: dict[str, Callable] = {
            "ping": self._handle_ping,
            "status": self._handle_status,
            "run_task": self._handle_run_task,
            "validate_task": self._handle_validate_task,
            "task_status": self._handle_task_status,
            "task_list": self._handle_task_list,
            "task_get": self._handle_task_get,
            "watch_path": self._handle_watch_path,
            "unwatch_path": self._handle_unwatch_path,
            "watch_status": self._handle_watch_status,
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the daemon: write PID file, open services, listen on IPC."""
        self._write_pid_file()
        atexit.register(self._remove_pid_file)

        self._open_services()

        # Crash recovery: mark incomplete tasks from a previous run as FAILED.
        self._recover_incomplete_tasks()

        self._server = DaemonIPCServer(
            self.socket_path,
            dispatch=self._dispatch,
        )

        # Install signal handlers for graceful shutdown.
        signal.signal(signal.SIGTERM, self._signal_handler)
        if hasattr(signal, "SIGINT"):
            signal.signal(signal.SIGINT, self._signal_handler)

        # Start the disturbance alerter.
        self._alerter = DisturbanceAlerter(
            ntfy_topic=self.ntfy_topic,
            ntfy_server=self.ntfy_server,
        )

        # Start the filesystem watcher if watch paths are configured.
        if self.watch_paths:
            self._watcher = FileWatcher(
                paths=self.watch_paths,
                on_change=self._on_file_changed,
                poll_interval=self.poll_interval,
            )
            self._watcher.start()

        # Start the periodic re-validation scheduler.
        self._scheduler = TaskScheduler(
            callback=self._validate_pending_tasks,
            interval=self.validation_interval,
        )
        self._scheduler.start()

        _logger.info(
            "mcpeanut daemon started",
            extra={
                "event": "daemon_started",
                "socket_path": self.socket_path,
                "workspace": self.workspace,
                "watch_paths": self.watch_paths,
                "ntfy_topic": self.ntfy_topic,
            },
        )

        # Serve forever in a background thread so the caller can
        # await shutdown.
        self._server_thread = threading.Thread(
            target=self._server.serve_forever,
            daemon=True,
        )
        self._server_thread.start()

        # Wait until stop is requested.
        self._stop.wait()

        self.stop()

    def stop(self) -> None:
        """Shut the daemon down gracefully."""
        _logger.info("mcpeanut daemon shutting down", extra={"event": "daemon_stopping"})
        if self._watcher is not None:
            self._watcher.stop()
        if self._scheduler is not None:
            self._scheduler.stop()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
        if self._mcp is not None:
            try:
                self._mcp.close()
            except Exception as exc:  # pragma: no cover - defensive
                _logger.warning(
                    "MCP shutdown error (ignored): %s", exc,
                    extra={"event": "daemon_mcp_shutdown_error"},
                )
        if self._task_store is not None:
            self._task_store.close()
        self._stop.set()
        _logger.info("mcpeanut daemon stopped", extra={"event": "daemon_stopped"})

    # ------------------------------------------------------------------
    # Services
    # ------------------------------------------------------------------

    def _open_services(self) -> None:
        """Open the persistent stores, coding engine, and worker pool.

        When MCP server config and an LLM provider are available, the
        engine is wired with :class:`McPeanutPatchHandler` so the daemon
        can perform real agent-driven file edits.  Otherwise it falls
        back to :class:`NullPatchHandler` (plan-only mode).
        """
        self._task_store = TaskStateStore(self.db_path)
        self._version_store = VersionStore(self.versions_dir)
        self._accuracy_suite = AccuracySuite(
            enable_regression=False,
            enable_consistency=False,
        )

        # ----------------------------------------------------------
        # MCP servers + tool registry + tool executor
        # ----------------------------------------------------------
        mcp = MCPServerManager()
        server_configs: list = []
        if self.servers_file:
            server_configs.extend(load_server_configs(self.servers_file))
        elif self.server:
            from peanut_mcp import StdioServerConfig

            server_configs.append(
                StdioServerConfig(
                    name="local",
                    command=self.server,
                    args=self.server_args,
                    cwd=self.workspace,
                )
            )
        else:
            persisted = get_user_setting("servers-file")
            if persisted:
                try:
                    server_configs.extend(load_server_configs(persisted))
                except ValueError:
                    pass
        for entry in self.remote_servers or []:
            name, separator, url = entry.partition("=")
            if separator and name.strip() and url.strip():
                from peanut_mcp import RemoteServerConfig

                server_configs.append(
                    RemoteServerConfig(name=name.strip(), url=url.strip())
                )

        if server_configs:
            mcp.load_servers(server_configs)
            mcp.start()
            tools = ToolRegistry.from_mcp(mcp.list_tools())
            tool_executor = ToolExecutor(mcp=mcp, registry=tools)
            self._mcp = mcp
        else:
            tool_executor = None

        # ----------------------------------------------------------
        # LLM provider + patch handler
        # ----------------------------------------------------------
        patch_handler = NullPatchHandler()
        if self.provider and self.model and tool_executor is not None:
            try:
                patch_handler = build_patch_handler(
                    provider_name=self.provider,
                    model=self.model,
                    executor=tool_executor,
                    version_store=self._version_store,
                    agent_config=AgentConfig(),
                )
                _logger.info(
                    "agent patch handler active",
                    extra={
                        "event": "daemon_agent_handler",
                        "provider": self.provider,
                        "model": self.model,
                    },
                )
            except ProviderError as exc:
                _logger.warning(
                    "could not build agent patch handler, falling back "
                    "to NullPatchHandler",
                    extra={
                        "event": "daemon_agent_handler_fallback",
                        "error": str(exc),
                    },
                )

        self._engine = CodingEngine(
            state_store=self._task_store,
            patch_handler=patch_handler,
            store=self._version_store,
            accuracy_suite=self._accuracy_suite,
        )
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="mcpeanut-task",
        )

    def _recover_incomplete_tasks(self) -> None:
        """Mark tasks left CREATED or IN_PROGRESS from a crashed run as FAILED.

        When the daemon restarts, any task that was never completed
        (neither COMPLETED nor FAILED) is flagged as interrupted so it
        doesn't linger in an indeterminate state forever.
        """
        if self._task_store is None:
            return

        task_ids = self._task_store.list_tasks()
        recovered = 0
        for task_id in task_ids:
            task = self._task_store.load_task(task_id)
            if task is None:
                continue
            if task.status in (
                TaskStatus.CREATED,
                TaskStatus.IN_PROGRESS,
            ):
                from mcpeanut.coding.models import InvestigationFinding

                task.status = TaskStatus.FAILED
                task.updated_at = time.time()
                task.findings.append(
                    InvestigationFinding(
                        file_path="<daemon>",
                        symbol="daemon",
                        detail=(
                            "daemon crashed or was restarted before this task "
                            "completed; marked FAILED on recovery"
                        ),
                    )
                )
                self._task_store.save_task(task)
                recovered += 1

        if recovered:
            _logger.warning(
                "recovered incomplete tasks",
                extra={"event": "daemon_crash_recovery", "recovered": recovered},
            )

    # ------------------------------------------------------------------
    # Signal handling
    # ------------------------------------------------------------------

    def _signal_handler(self, signum, frame) -> None:  # type: ignore[arg-type]
        _logger.info(
            "daemon received signal %s", signum, extra={"event": "daemon_signal"}
        )
        self._stop.set()

    # ------------------------------------------------------------------
    # PID file
    # ------------------------------------------------------------------

    def _write_pid_file(self) -> None:
        try:
            with open(self.pid_file, "w") as f:
                f.write(str(os.getpid()))
        except OSError as exc:
            _logger.warning(
                "could not write pid file: %s", exc,
                extra={"event": "daemon_pid_file_error", "error": str(exc)},
            )

    def _remove_pid_file(self) -> None:
        try:
            if os.path.exists(self.pid_file):
                os.unlink(self.pid_file)
        except OSError:
            pass

    @staticmethod
    def read_pid() -> Optional[int]:
        try:
            with open(DEFAULT_PID_FILE, "r") as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            return None

    # ------------------------------------------------------------------
    # IPC dispatch
    # ------------------------------------------------------------------

    def _dispatch(self, request) -> object:
        from mcpeanut.daemon.protocol import DaemonResponse

        handler = self._handlers.get(request.cmd)
        if handler is None:
            return DaemonResponse(
                ok=False, error=f"unknown command: {request.cmd}"
            )
        try:
            result = handler(request)
            return DaemonResponse(ok=True, result=result)
        except Exception as exc:  # noqa: BLE001
            _logger.exception(
                "daemon command %s failed", request.cmd,
                extra={"event": "daemon_command_error", "cmd": request.cmd, "error": str(exc)},
            )
            return DaemonResponse(ok=False, error=str(exc))

    # ------------------------------------------------------------------
    # Command handlers
    # ------------------------------------------------------------------

    def _handle_ping(self, request) -> dict:
        return {"status": "ok"}

    def _handle_status(self, request) -> dict:
        return {
            "daemon": "running",
            "workspace": self.workspace,
            "pid": os.getpid(),
        }

    def _handle_run_task(self, request) -> dict:
        args = request.args or {}
        prompt = args.get("prompt", "")
        if not prompt:
            return {"error": "prompt is required"}

        workspace = args.get("workspace", self.workspace)

        if self._task_store is None or self._executor is None:
            return {"error": "daemon services not initialized"}

        import time
        import uuid
        from mcpeanut.coding import extract_requirements
        from mcpeanut.coding.models import TaskState, TaskStatus

        task_id = f"task_{uuid.uuid4().hex[:12]}"
        now = time.time()
        requirements = extract_requirements(prompt)
        task = TaskState(
            task_id=task_id,
            request=prompt,
            workspace=workspace,
            requirements=requirements,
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

    def _run_task_async(self, task_id: str, prompt: str, workspace: str) -> None:
        """Worker: run engine.run(task_id) in the pool and track completion."""
        try:
            if self._engine is None:
                return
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
            if self._task_store is not None:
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

    def _handle_validate_task(self, request) -> dict:
        args = request.args or {}
        task_id = request.task_id or args.get("task_id")
        if not task_id:
            return {"error": "task_id is required"}

        if self._task_store is None or self._version_store is None:
            return {"error": "daemon services not initialized"}

        task = self._task_store.load_task(task_id)
        if task is None:
            return {"error": f"task {task_id!r} not found"}

        from mcpeanut.validation import ValidationReport, validate_task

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

    def _handle_task_status(self, request) -> dict:
        args = request.args or {}
        task_id = request.task_id or args.get("task_id")
        if not task_id:
            return {"error": "task_id is required"}

        if self._task_store is None:
            return {"error": "daemon services not initialized"}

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

    def _handle_task_list(self, request) -> dict:
        if self._task_store is None:
            return {"error": "daemon services not initialized"}

        task_ids = self._task_store.list_tasks()
        tasks = []
        for task_id in task_ids:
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

    def _handle_task_get(self, request) -> dict:
        args = request.args or {}
        task_id = request.task_id or args.get("task_id")
        if not task_id:
            return {"error": "task_id is required"}

        if self._task_store is None:
            return {"error": "daemon services not initialized"}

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

    def _handle_watch_path(self, request) -> dict:
        args = request.args or {}
        path = args.get("path")
        if not path:
            return {"error": "path is required"}
        self.add_watch_path(path)
        return {
            "path": path,
            "status": "watching",
        }

    def _handle_unwatch_path(self, request) -> dict:
        args = request.args or {}
        path = args.get("path")
        if not path:
            return {"error": "path is required"}
        self.remove_watch_path(path)
        return {
            "path": path,
            "status": "unwatched",
        }

    def _handle_watch_status(self, request) -> dict:
        return {
            "watch_paths": self.watch_paths,
            "watcher_running": self._watcher is not None and self._watcher.watching,
            "scheduler_running": self._scheduler is not None and self._scheduler.running,
        }

    # ------------------------------------------------------------------
    # Watcher / scheduler callbacks
    # ------------------------------------------------------------------

    def _on_file_changed(self, path: str) -> None:
        """Called by the filesystem watcher when a watched file changes.

        Re-validates any task that has a patch touching the changed file.
        """
        _logger.info(
            "file changed in watched path",
            extra={"event": "file_changed", "path": path},
        )

        if self._task_store is None or self._version_store is None:
            return

        # Find tasks with patches touching this file and re-validate them.
        # We iterate over all tasks in the store; for each patch whose
        # path matches the changed file, run validate_task.
        task_ids = self._list_task_ids()
        for task_id in task_ids:
            task = self._task_store.load_task(task_id)
            if task is None:
                continue
            touches = any(
                patch.path == path for patch in task.patches
            )
            if not touches:
                continue

            results = validate_task(
                task,
                store=self._version_store,
                workspace=task.workspace,
            )
            from mcpeanut.validation import ValidationReport
            report = ValidationReport(
                task_id=task.task_id, results=tuple(results)
            )

            if not report.all_matched:
                for result in report.results:
                    if not result.matched or not result.round_trip_ok:
                        self._alerter.report_validation_result(
                            task_id=task.task_id,
                            result=result,
                        )

    def _validate_pending_tasks(self) -> None:
        """Periodically re-validate all pending/failed tasks."""
        if self._task_store is None or self._version_store is None:
            return

        task_ids = self._list_task_ids()
        for task_id in task_ids:
            task = self._task_store.load_task(task_id)
            if task is None:
                continue

            # Only re-validate tasks that are not COMPLETED.
            if task.status == "COMPLETED":
                continue

            results = validate_task(
                task,
                store=self._version_store,
                workspace=task.workspace,
            )
            from mcpeanut.validation import ValidationReport
            report = ValidationReport(
                task_id=task.task_id, results=tuple(results)
            )

            if not report.all_matched:
                for result in report.results:
                    if not result.matched or not result.round_trip_ok:
                        self._alerter.report_validation_result(
                            task_id=task.task_id,
                            result=result,
                        )

    def _list_task_ids(self) -> list[str]:
        """List all task IDs in the store."""
        if self._task_store is None:
            return []
        # The store doesn't expose a list-all method yet; scan for
        # task IDs from the patches table.  This is a best-effort
        # implementation used by the watcher/scheduler.
        try:
            rows = self._task_store._conn.execute(
                "SELECT DISTINCT task_id FROM patches"
            ).fetchall()
            return [row[0] for row in rows]
        except Exception:  # noqa: BLE001
            return []

    # ------------------------------------------------------------------
    # Path management
    # ------------------------------------------------------------------

    def add_watch_path(self, path: str) -> None:
        """Add a path to the watcher's watch list."""
        resolved = str(Path(path).resolve())
        if resolved not in self.watch_paths:
            self.watch_paths.append(resolved)
        if self._watcher is not None:
            self._watcher.add_path(resolved)
        else:
            # Start the watcher on demand.
            self._watcher = FileWatcher(
                paths=self.watch_paths,
                on_change=self._on_file_changed,
                poll_interval=self.poll_interval,
            )
            self._watcher.start()

    def remove_watch_path(self, path: str) -> None:
        """Remove a path from the watcher's watch list."""
        resolved = str(Path(path).resolve())
        self.watch_paths = [p for p in self.watch_paths if p != resolved]
        if self._watcher is not None:
            self._watcher.remove_path(resolved)


def run_daemon(
    *,
    socket_path: Optional[str] = None,
    pid_file: Optional[str] = None,
    workspace: str = ".",
    db_path: Optional[str] = None,
    versions_dir: Optional[str] = None,
    ntfy_topic: Optional[str] = None,
    ntfy_server: str = DEFAULT_NTFY_SERVER,
    watch_paths: Optional[list[str]] = None,
    poll_interval: float = 5.0,
    validation_interval: float = 300.0,
    max_workers: int = 2,
    servers_file: Optional[str] = None,
    server: Optional[str] = None,
    server_args: Optional[list[str]] = None,
    remote_servers: Optional[list[str]] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> None:
    """Entry point for `mcpeanut daemon`."""
    daemon = McPeanutDaemon(
        socket_path=socket_path,
        pid_file=pid_file,
        workspace=workspace,
        db_path=db_path,
        versions_dir=versions_dir,
        ntfy_topic=ntfy_topic,
        ntfy_server=ntfy_server,
        watch_paths=watch_paths,
        poll_interval=poll_interval,
        validation_interval=validation_interval,
        max_workers=max_workers,
        servers_file=servers_file,
        server=server,
        server_args=server_args,
        remote_servers=remote_servers,
        provider=provider,
        model=model,
    )
    daemon.start()


def is_daemon_running(socket_path: Optional[str] = None) -> bool:
    """Return True if the daemon is accepting connections."""
    path = socket_path or default_socket_path()
    return send_request(
        __import__("mcpeanut.daemon.protocol", fromlist=["DaemonRequest"]).DaemonRequest(
            cmd="ping"
        ),
        path,
        timeout=2.0,
    ).ok


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="mcpeanut.daemon.daemon")
    parser.add_argument("--socket", default=None)
    parser.add_argument("--pid-file", default=None)
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--db", default=None)
    parser.add_argument("--versions-dir", default=None)
    parser.add_argument("--ntfy-topic", default=None)
    parser.add_argument("--ntfy-server", default=DEFAULT_NTFY_SERVER)
    parser.add_argument("--watch-path", action="append", default=None)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--validation-interval", type=float, default=300.0)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--servers-file", default=None)
    parser.add_argument("--server", default=None)
    parser.add_argument("--server-arg", action="append", default=None)
    parser.add_argument("--remote", action="append", default=None)
    parser.add_argument("--provider", default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    run_daemon(
        socket_path=args.socket,
        pid_file=args.pid_file,
        workspace=args.workspace,
        db_path=args.db,
        versions_dir=args.versions_dir,
        ntfy_topic=args.ntfy_topic,
        ntfy_server=args.ntfy_server,
        watch_paths=args.watch_path,
        poll_interval=args.poll_interval,
        validation_interval=args.validation_interval,
        max_workers=args.max_workers,
        servers_file=args.servers_file,
        server=args.server,
        server_args=args.server_args,
        remote_servers=args.remote,
        provider=args.provider,
        model=args.model,
    )
    sys.exit(0)
