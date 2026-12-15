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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

from mcpeanut.coding import (
    CodingEngine,
    TaskStateStore,
    TaskStatus,
)
from mcpeanut.daemon import config_apply
from mcpeanut.daemon.alerts import DEFAULT_NTFY_SERVER, DisturbanceAlerter
from mcpeanut.daemon.disturbance import DisturbanceService
from mcpeanut.daemon.ipc import DaemonIPCServer, default_socket_path, send_request
from mcpeanut.daemon.services import build_services
from mcpeanut.daemon.task_service import TaskService
from mcpeanut.daemon.scheduler import TaskScheduler
from mcpeanut.daemon.watcher import FileWatcher
from peanut_logging import get_logger
from mcpeanut.config import DaemonConfig, reload_config
from mcpeanut.validation import AccuracySuite
from mcpeanut.versioning import VersionStore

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
        base_url: Optional[str] = None,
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
        self.base_url = base_url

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
        self._disturbance: Optional[DisturbanceService] = None

        # Set in _open_services; handlers delegate to it.
        self._task_service: Optional[TaskService] = None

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
            "reload": self._handle_reload,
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
            jitter=min(5.0, self.validation_interval * 0.1),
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
        """Build all singletons via daemon.services.build_services."""
        services = build_services(
            db_path=self.db_path,
            versions_dir=self.versions_dir,
            workspace=self.workspace,
            servers_file=self.servers_file,
            server=self.server,
            server_args=self.server_args,
            remote_servers=self.remote_servers,
            provider=self.provider,
            model=self.model,
            base_url=self.base_url,
            max_workers=self.max_workers,
            ntfy_topic=self.ntfy_topic,
            ntfy_server=self.ntfy_server,
        )
        self._task_store = services.task_store
        self._version_store = services.version_store
        self._accuracy_suite = services.accuracy_suite
        self._engine = services.engine
        self._executor = services.executor
        self._alerter = services.alerter
        self._disturbance = services.disturbance
        self._mcp = services.mcp
        self._task_service = TaskService(
            task_store=services.task_store,
            version_store=services.version_store,
            engine=services.engine,
            executor=services.executor,
            default_workspace=self.workspace,
        )

    def _recover_incomplete_tasks(self) -> None:
        """Re-queue tasks left CREATED or IN_PROGRESS by a crashed run.

        A task that was mid-flight is reset to PENDING and re-submitted;
        CodingEngine skips steps already recorded in the task's
        persisted completed_step_ids checkpoint. (Previously recovery
        marked every incomplete task FAILED and threw the work away.)
        """
        if self._task_store is None:
            return

        task_ids = self._task_store.list_tasks()
        recovered = 0
        resumed_ids: list[str] = []
        for task_id in task_ids:
            task = self._task_store.load_task(task_id)
            if task is None:
                continue
            if task.status in (
                TaskStatus.CREATED,
                TaskStatus.IN_PROGRESS,
            ):
                from mcpeanut.coding.models import InvestigationFinding

                task.status = TaskStatus.PENDING
                task.updated_at = time.time()
                task.findings.append(
                    InvestigationFinding(
                        file_path="<daemon>",
                        symbol="daemon",
                        detail=(
                            "daemon restarted before this task completed; "
                            "resuming from saved checkpoint"
                        ),
                    )
                )
                self._task_store.save_task(task)
                recovered += 1
                resumed_ids.append(task_id)

        resumed = 0
        if resumed_ids and self._task_service is not None:
            for task_id in resumed_ids:
                if self._task_service.resume_task(task_id):
                    resumed += 1

        if recovered:
            _logger.warning(
                "recovered incomplete tasks",
                extra={
                    "event": "daemon_crash_recovery",
                    "recovered": recovered,
                    "resumed": resumed,
                },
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

    # Task-command handlers delegate to TaskService (daemon.task_service);
    # until _open_services constructs it they report not-initialized,
    # matching the pre-extraction behaviour.

    def _handle_run_task(self, request) -> dict:
        if self._task_service is None:
            return {"error": "daemon services not initialized"}
        return self._task_service.handle_run_task(request)

    def _handle_validate_task(self, request) -> dict:
        if self._task_service is None:
            return {"error": "daemon services not initialized"}
        return self._task_service.handle_validate_task(request)

    def _handle_task_status(self, request) -> dict:
        if self._task_service is None:
            return {"error": "daemon services not initialized"}
        return self._task_service.handle_task_status(request)

    def _handle_task_list(self, request) -> dict:
        if self._task_service is None:
            return {"error": "daemon services not initialized"}
        return self._task_service.handle_task_list(request)

    def _handle_task_get(self, request) -> dict:
        if self._task_service is None:
            return {"error": "daemon services not initialized"}
        return self._task_service.handle_task_get(request)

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

    def _handle_reload(self, request) -> dict:
        """Phase F: re-read mcpeanut.yaml and apply live-safe changes."""
        reload_config()
        summary = self.apply_config(DaemonConfig.load())
        _logger.info(
            "daemon configuration reloaded",
            extra={"event": "daemon_config_reload", "applied": summary["applied"]},
        )
        return {"status": "reloaded", **summary}

    def apply_config(self, cfg: DaemonConfig) -> dict:
        """Apply *cfg* in place; implementation in daemon.config_apply."""
        return config_apply.apply_config(self, cfg)

    # ------------------------------------------------------------------
    # Watcher / scheduler callbacks
    # ------------------------------------------------------------------

    def _on_file_changed(self, path: str) -> None:
        """Watcher callback — delegates to DisturbanceService."""
        if self._disturbance is not None:
            self._disturbance.on_file_changed(path)

    def _validate_pending_tasks(self) -> None:
        """Scheduler callback — sweeps stale FAILED/IN_PROGRESS tasks."""
        if self._disturbance is not None:
            self._disturbance.sweep(
                older_than_seconds=self.validation_interval
            )

    def _list_task_ids(self) -> list[str]:
        """List all task IDs in the store (via the public store API)."""
        if self._task_store is None:
            return []
        return self._task_store.list_tasks()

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
    base_url: Optional[str] = None,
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
        base_url=base_url,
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
    parser.add_argument("--base-url", default=None)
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
        base_url=args.base_url,
    )
    sys.exit(0)
