"""``mcpeanut tasks`` / ``mcpeanut task <id>`` subcommand — list and inspect coding tasks.

Usage::
    mcpeanut tasks [--json]
    mcpeanut task <task-id> [--json]

Lists all coding tasks known to the background daemon, or inspects a
single task's steps, patches, findings, and validation results.

The daemon must be running (`mcpeanut daemon start`) for this to work.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import List, Optional

from mcpeanut.daemon.ipc import default_socket_path, daemon_is_running, send_request
from mcpeanut.daemon.protocol import DaemonRequest
from mcpeanut.console.output import output


def build_task_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcpeanut task",
        description=(
            "List or inspect coding tasks managed by the background "
            "daemon. Use `mcpeanut tasks` to list all tasks, or "
            "`mcpeanut task <id>` to inspect one task in detail."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=False)

    # ------------------------------------------------------------------
    # mcpeanut tasks
    # ------------------------------------------------------------------
    tasks = subparsers.add_parser(
        "tasks", help="List all coding tasks."
    )
    tasks.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit a JSON report instead of human-readable text.",
    )
    tasks.set_defaults(func=_run_task_list)

    # ------------------------------------------------------------------
    # mcpeanut task <id>
    # ------------------------------------------------------------------
    task_cmd = subparsers.add_parser(
        "task", help="Inspect one coding task."
    )
    task_cmd.add_argument(
        "task_id",
        help="Id of the task to inspect.",
    )
    task_cmd.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit a JSON report instead of human-readable text.",
    )
    task_cmd.add_argument(
        "--wait",
        action="store_true",
        default=False,
        help="Poll task status until it reaches a terminal state "
        "(COMPLETED or FAILED) before printing details.",
    )
    task_cmd.set_defaults(func=_run_task_get)

    return parser


# ------------------------------------------------------------------
# Subcommand handlers
# ------------------------------------------------------------------


def _run_task_list(args: argparse.Namespace) -> int:
    socket_path = default_socket_path()
    if not daemon_is_running(socket_path):
        output.error(
            "Daemon is not running. Start it with: mcpeanut daemon start"
        )
        return 2

    request = DaemonRequest(
        cmd="task_list",
        task_id=None,
        workspace=".",
        args={},
    )
    response = send_request(request, socket_path)

    if args.json:
        output.json(response.result if response.ok else {"error": response.error})
        return 0 if response.ok else 1

    if not response.ok:
        output.error(response.error or "failed to list tasks")
        return 1

    tasks = response.result.get("tasks", [])
    if not tasks:
        output.info("No tasks found.")
        return 0

    output.info(f"{len(tasks)} task(s):")
    for t in tasks:
        output.info(
            f"  {t['task_id']}: {t['status']}  "
            f"(patches={t['patch_count']}, findings={t['finding_count']})  "
            f"{t['request'][:80]}"
        )
    return 0


def _run_task_get(args: argparse.Namespace) -> int:
    socket_path = default_socket_path()
    if not daemon_is_running(socket_path):
        output.error(
            "Daemon is not running. Start it with: mcpeanut daemon start"
        )
        return 2

    # --wait: poll task_status until terminal before printing details.
    if args.wait:
        deadline = time.time() + 300.0  # 5 minute cap
        while time.time() < deadline:
            time.sleep(2.0)
            status_resp = send_request(
                DaemonRequest(
                    cmd="task_status",
                    task_id=args.task_id,
                    workspace=".",
                    args={"task_id": args.task_id},
                ),
                socket_path,
            )
            if not status_resp.ok:
                output.error(
                    f"Failed to poll status for {args.task_id}: "
                    f"{status_resp.error}"
                )
                return 1
            status = status_resp.result.get("status")
            if status in ("completed", "failed"):
                output.info(
                    f"Task {args.task_id} reached terminal state: {status}"
                )
                break
        else:
            output.error(
                f"Task {args.task_id} did not reach terminal state "
                f"within 5 minutes."
            )
            return 1

    request = DaemonRequest(
        cmd="task_get",
        task_id=args.task_id,
        workspace=".",
        args={"task_id": args.task_id},
    )
    response = send_request(request, socket_path)

    if args.json:
        output.json(response.result if response.ok else {"error": response.error})
        return 0 if response.ok else 1

    if not response.ok:
        output.error(response.error or f"task {args.task_id!r} not found")
        return 1

    task = response.result
    output.info(f"Task {task['task_id']}")
    output.info(f"  status:  {task['status']}")
    output.info(f"  workspace: {task['workspace']}")
    output.info(f"  created:  {task['created_at']}")
    output.info(f"  updated:  {task['updated_at']}")
    output.info(f"  request:  {task['request']}")
    output.info(f"  patches:  {len(task.get('patches', []))}")
    output.info(f"  findings: {len(task.get('findings', []))}")
    output.info(f"  validations: {len(task.get('validations', []))}")

    if task.get("steps"):
        output.info("  steps:")
        for s in task["steps"]:
            output.info(f"    - {s['step_id']}: {s['description']} ({', '.join(s['files'])})")

    if task.get("findings"):
        output.info("  findings:")
        for f in task["findings"]:
            output.info(f"    - {f['file_path']}:{f['symbol']}: {f['detail']}")

    if task.get("validations"):
        output.info("  validations:")
        for v in task["validations"]:
            status = "ok" if v["matched"] else "MISMATCH"
            rt = "round-trip ok" if v["round_trip_ok"] else "round-trip FAIL"
            output.info(
                f"    - {v['path']}: {status} ({rt}) — {v['message']}"
            )

    return 0


def run_task_command(argv: Optional[List[str]] = None) -> int:
    """Handle `mcpeanut tasks` / `mcpeanut task <id>`. Returns exit code."""
    parser = build_task_parser()
    args = parser.parse_args(argv)

    if not hasattr(args, "func"):
        # No subcommand given; default to listing tasks.
        args.command = "tasks"
        return _run_task_list(args)

    return args.func(args)


def main() -> None:
    """Console-script entry point for the task CLI."""
    sys.exit(run_task_command())


if __name__ == "__main__":
    main()
