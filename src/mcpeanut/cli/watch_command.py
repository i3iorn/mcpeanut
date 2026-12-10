"""``mcpeanut watch`` subcommand — register a path for disturbance watching.

Usage::
    mcpeanut watch <path>
    mcpeanut watch <path> --json

Registers a directory with the background daemon's filesystem watcher.
When any Python file under the path changes, the daemon re-validates
tasks that touch the changed file and reports disturbances (diff
mismatches, accuracy check failures, regressions) to the JSONL log and
optionally to an ntfy topic.

The daemon must be running (`mcpeanut daemon start`) for this to work.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from mcpeanut.daemon.ipc import default_socket_path, daemon_is_running, send_request
from mcpeanut.daemon.protocol import DaemonRequest
from mcpeanut.console.output import output


def build_watch_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcpeanut watch",
        description=(
            "Register a directory with the background daemon's "
            "filesystem watcher. When files change, the daemon "
            "re-validates affected tasks and reports disturbances."
        ),
    )
    parser.add_argument(
        "path",
        help="Directory path to watch for changes.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit a JSON report instead of human-readable text.",
    )
    return parser


def run_watch_command(argv: Optional[List[str]] = None) -> int:
    """Handle `mcpeanut watch ...`. Returns the process exit code."""
    parser = build_watch_parser()
    args = parser.parse_args(argv)

    socket_path = default_socket_path()
    if not daemon_is_running(socket_path):
        output.error(
            "Daemon is not running. Start it with: mcpeanut daemon start"
        )
        return 2

    request = DaemonRequest(
        cmd="watch_path",
        task_id=None,
        workspace=".",
        args={
            "path": args.path,
        },
    )
    response = send_request(request, socket_path)

    if args.json:
        output.json(
            {
                "ok": response.ok,
                "path": args.path,
                "result": response.result,
                "error": response.error,
            }
        )
    else:
        if response.ok:
            output.success(
                f"Watching {args.path} for changes (daemon socket: {socket_path})."
            )
        else:
            output.error(response.error or "failed to register watch path")
            return 1

    return 0


def main() -> None:
    """Console-script entry point for the watch CLI."""
    sys.exit(run_watch_command())


if __name__ == "__main__":
    main()
