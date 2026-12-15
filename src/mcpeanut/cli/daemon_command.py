"""``mcpeanut daemon`` subcommand — lifecycle management for the background daemon.

Usage::
    mcpeanut daemon start [--workspace PATH] [--db PATH] [--versions-dir PATH]
    mcpeanut daemon stop
    mcpeanut daemon status
    mcpeanut daemon reload
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from mcpeanut.config import (
    DaemonConfig,
    get_user_setting,
)
from mcpeanut.daemon import DEFAULT_PID_FILE, is_daemon_running, run_daemon
from mcpeanut.daemon.ipc import default_socket_path, send_request
from mcpeanut.daemon.protocol import DaemonRequest
from mcpeanut.console.output import output


def build_daemon_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcpeanut daemon",
        description=(
            "Manage the mcpeanut background daemon. The daemon runs "
            "continuously, validating coding tasks and surfacing "
            "disturbances. Use `mcpeanut daemon start` to launch it, "
            "then `mcpeanut <cmd>` to send work to it over IPC."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ------------------------------------------------------------------
    # daemon start
    # ------------------------------------------------------------------
    start = subparsers.add_parser(
        "start", help="Start the background daemon."
    )
    start.add_argument(
        "--workspace",
        default=".",
        help="Workspace directory for the daemon (default: current directory).",
    )
    start.add_argument(
        "--db",
        default=None,
        help="Path to the coding task SQLite database "
        "(default: <workspace>/mcpeanut_coding.db).",
    )
    start.add_argument(
        "--versions-dir",
        default=None,
        help="Path to the version store directory "
        "(default: .mcpeanut_versions in the workspace).",
    )
    start.add_argument(
        "--pid-file",
        default=None,
        help="Path to the daemon PID file.",
    )
    start.add_argument(
        "--socket",
        default=None,
        help="IPC socket path for the daemon.",
    )
    start.add_argument(
        "--watch-path",
        action="append",
        default=None,
        help="Directory path to watch for changes (can be specified multiple times).",
    )
    start.add_argument(
        "--poll-interval",
        type=float,
        default=None,
        help="Filesystem watcher poll interval in seconds "
        "(default: from mcpeanut.yaml daemon.poll_interval).",
    )
    start.add_argument(
        "--validation-interval",
        type=float,
        default=None,
        help="Periodic re-validation interval in seconds "
        "(default: from mcpeanut.yaml daemon.validation_interval).",
    )
    start.add_argument(
        "--ntfy-topic",
        default=None,
        help="ntfy topic to publish disturbance alerts to "
        "(default: from mcpeanut.yaml daemon.ntfy_topic).",
    )
    start.add_argument(
        "--ntfy-server",
        default=None,
        help="ntfy server base URL "
        "(default: from mcpeanut.yaml daemon.ntfy_server).",
    )
    start.add_argument(
        "--servers-file",
        default=None,
        help="Path to MCP servers JSON config file "
        "(default: from mcpeanut.yaml or persisted setting).",
    )
    start.add_argument(
        "--server",
        default=None,
        help="Command to start a local stdio MCP server.",
    )
    start.add_argument(
        "--server-arg",
        action="append",
        default=None,
        help="Argument to pass to the local MCP server "
        "(can be specified multiple times, requires --server).",
    )
    start.add_argument(
        "--remote",
        action="append",
        default=None,
        help="Remote MCP server as NAME=URL "
        "(can be specified multiple times).",
    )
    start.add_argument(
        "--provider",
        default=None,
        help="LLM provider name for agent-driven patch application "
        "(default: from mcpeanut.yaml llm.default).",
    )
    start.add_argument(
        "--model",
        default=None,
        help="LLM model name for agent-driven patch application "
        "(default: from mcpeanut.yaml llm.default).",
    )
    start.add_argument(
        "--base-url",
        default=None,
        help="Endpoint URL for an HTTP LLM provider (Ollama or "
        "OpenAI-compatible local server).",
    )
    start.add_argument(
        "--foreground",
        action="store_true",
        default=False,
        help="Run the daemon in the foreground (do not detach).",
    )
    start.set_defaults(func=_run_daemon_start)

    # ------------------------------------------------------------------
    # daemon stop
    # ------------------------------------------------------------------
    stop = subparsers.add_parser("stop", help="Stop the background daemon.")
    stop.add_argument(
        "--pid-file",
        default=None,
        help="Path to the daemon PID file.",
    )
    stop.set_defaults(func=_run_daemon_stop)

    # ------------------------------------------------------------------
    # daemon status
    # ------------------------------------------------------------------
    status = subparsers.add_parser(
        "status", help="Check if the background daemon is running."
    )
    status.add_argument(
        "--pid-file",
        default=None,
        help="Path to the daemon PID file.",
    )
    status.set_defaults(func=_run_daemon_status)

    # ------------------------------------------------------------------
    # daemon reload
    # ------------------------------------------------------------------
    reload_parser = subparsers.add_parser(
        "reload",
        help=(
            "Re-read mcpeanut.yaml in the running daemon and apply "
            "live-safe changes (watch paths, intervals, ntfy)."
        ),
    )
    reload_parser.add_argument(
        "--socket",
        default=None,
        help="Path to the daemon IPC socket.",
    )
    reload_parser.set_defaults(func=_run_daemon_reload)

    return parser


# ------------------------------------------------------------------
# Subcommand handlers
# ------------------------------------------------------------------


def _run_daemon_start(args: argparse.Namespace) -> int:
    config = DaemonConfig()
    workspace = str(Path(args.workspace).resolve())
    db_path = args.db or config.db_path or str(
        Path(workspace) / "mcpeanut_coding.db"
    )
    versions_dir = args.versions_dir or config.versions_dir or str(
        Path(workspace) / ".mcpeanut_versions"
    )
    pid_file = args.pid_file or config.pid_file or DEFAULT_PID_FILE
    socket_path = args.socket or config.socket_path or default_socket_path()

    if is_daemon_running(socket_path):
        output.info("Daemon is already running.")
        return 0

    watch_paths = args.watch_path or config.watch_paths
    poll_interval = args.poll_interval or config.poll_interval
    validation_interval = (
        args.validation_interval or config.validation_interval
    )
    ntfy_topic = args.ntfy_topic or config.ntfy_topic
    ntfy_server = args.ntfy_server or config.ntfy_server
    servers_file = args.servers_file or get_user_setting("servers-file")
    provider = (
        args.provider
        or get_user_setting("llm.provider")
    )
    model = (
        args.model
        or get_user_setting("llm.model")
    )
    base_url = (
        args.base_url
        or get_user_setting("llm.base_url")
    )

    if args.foreground:
        output.info(f"Starting daemon in foreground on {socket_path}...")
        run_daemon(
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
            servers_file=servers_file,
            server=args.server,
            server_args=args.server_arg or [],
            remote_servers=args.remote or [],
            provider=provider,
            model=model,
            base_url=base_url,
        )
        return 0

    # Detach: launch the daemon as a subprocess.
    cmd = [
        sys.executable,
        "-m",
        "mcpeanut.daemon.daemon",
        "--socket",
        socket_path,
        "--pid-file",
        pid_file,
        "--workspace",
        workspace,
    ]
    if db_path:
        cmd += ["--db", db_path]
    if versions_dir:
        cmd += ["--versions-dir", versions_dir]
    if ntfy_topic:
        cmd += ["--ntfy-topic", ntfy_topic]
    if ntfy_server:
        cmd += ["--ntfy-server", ntfy_server]
    if watch_paths:
        for p in watch_paths:
            cmd += ["--watch-path", p]
    cmd += ["--poll-interval", str(poll_interval)]
    cmd += ["--validation-interval", str(validation_interval)]
    if servers_file:
        cmd += ["--servers-file", servers_file]
    if args.server:
        cmd += ["--server", args.server]
    if args.server_arg:
        for a in args.server_arg:
            cmd += ["--server-arg", a]
    if args.remote:
        for r in args.remote:
            cmd += ["--remote", r]
    if provider:
        cmd += ["--provider", provider]
    if model:
        cmd += ["--model", model]
    if base_url:
        cmd += ["--base-url", base_url]

    try:
        if sys.platform == "win32":
            proc = subprocess.Popen(
                cmd,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            proc = subprocess.Popen(
                cmd,
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except OSError as exc:
        output.error(f"Failed to start daemon: {exc}")
        return 1

    # Wait briefly for the daemon to become reachable.
    for _ in range(20):
        time.sleep(0.25)
        if is_daemon_running(socket_path):
            output.success(
                f"Daemon started (PID {proc.pid}, socket {socket_path})."
            )
            return 0

    output.error("Daemon did not become reachable in time.")
    return 1


def _run_daemon_stop(args: argparse.Namespace) -> int:
    pid_file = args.pid_file or DEFAULT_PID_FILE

    pid = _read_pid(pid_file)
    if pid is None:
        output.info("No PID file found; daemon may not be running.")
        return 0

    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        # Process may already be gone.
        pass

    # Wait for it to exit.
    for _ in range(20):
        time.sleep(0.25)
        try:
            os.kill(pid, 0)  # check if still alive
        except OSError:
            output.success(f"Daemon (PID {pid}) stopped.")
            _remove_pid_file(pid_file)
            return 0

    output.warning(
        f"Daemon (PID {pid}) did not stop in time; it may still be running."
    )
    return 1


def _run_daemon_status(args: argparse.Namespace) -> int:
    pid_file = args.pid_file or DEFAULT_PID_FILE
    socket_path = default_socket_path()

    pid = _read_pid(pid_file)
    running = is_daemon_running(socket_path)

    if running:
        output.success(f"Daemon is running (PID {pid}, socket {socket_path}).")
        return 0
    if pid is not None:
        output.warning(
            f"PID file exists (PID {pid}) but daemon is not responding."
        )
        return 1
    output.info("Daemon is not running.")
    return 1


def _run_daemon_reload(args: argparse.Namespace) -> int:
    socket_path = args.socket or default_socket_path()

    if not is_daemon_running(socket_path):
        output.error(
            "Daemon is not running. Start it with: mcpeanut daemon start"
        )
        return 2

    response = send_request(DaemonRequest(cmd="reload"), socket_path)
    if not response.ok:
        output.error(f"Reload failed: {response.error}")
        return 1

    result = response.result or {}
    for change in result.get("applied", []):
        output.success(f"applied: {change}")
    for item in result.get("restart_required", []):
        output.warning(f"requires restart: {item}")
    if not result.get("applied") and not result.get("restart_required"):
        output.info("Configuration reloaded (no changes).")
    return 0


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _read_pid(pid_file: str) -> Optional[int]:
    try:
        with open(pid_file, "r") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _remove_pid_file(pid_file: str) -> None:
    try:
        os.unlink(pid_file)
    except OSError:
        pass


def run_daemon_command(argv: Optional[List[str]] = None) -> int:
    """Entry point for ``mcpeanut daemon ...``."""
    parser = build_daemon_parser()
    args = parser.parse_args(argv)
    return args.func(args)


def main() -> None:
    """Console-script entry point for the daemon CLI."""
    sys.exit(run_daemon_command())


if __name__ == "__main__":
    main()
