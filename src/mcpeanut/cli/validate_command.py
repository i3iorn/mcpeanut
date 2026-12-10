"""`mcpeanut validate` subcommand — validate a coding task's patches against claimed diffs.

Usage::
    mcpeanut validate <task-id>
    mcpeanut validate <task-id> --workspace /path/to/repo --json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from mcpeanut.coding import TaskStateStore
from mcpeanut.console.output import output
from mcpeanut.validation import ValidationReport, validate_task
from mcpeanut.versioning import VersionStore


def build_validate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcpeanut validate",
        description=(
            "Validate a coding task's applied patches against the diffs the "
            "LLM claimed to make. Recovers each file's original content from "
            "the pre-step snapshot and diffs it against the file on disk."
        ),
    )
    parser.add_argument(
        "task_id",
        help="Id of the coding task to validate (from mcpeanut coding).",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Path to the coding task SQLite database "
        "(default: <workspace>/mcpeanut_coding.db).",
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Path to the repository/workspace (default: current directory).",
    )
    parser.add_argument(
        "--versions-dir",
        default=None,
        help="Path to the version store directory "
        "(default: .mcpeanut_versions in the workspace).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit a JSON report instead of human-readable text.",
    )
    return parser


def run_validate_command(argv: List[str]) -> int:
    """Handle `mcpeanut validate ...`. Returns the process exit code."""
    parser = build_validate_parser()
    args = parser.parse_args(argv)

    workspace = Path(args.workspace).resolve()
    db_path = args.db or str(workspace / "mcpeanut_coding.db")
    versions_dir = args.versions_dir or str(workspace / ".mcpeanut_versions")

    store = TaskStateStore(db_path)
    try:
        task = store.load_task(args.task_id)
        if task is None:
            output.error(f"Task {args.task_id!r} not found in {db_path}")
            return 1

        version_store = VersionStore(versions_dir)
        results = validate_task(
            task, store=version_store, workspace=str(workspace)
        )
        report = ValidationReport(task_id=task.task_id, results=tuple(results))

        if args.json:
            payload = {
                "task_id": report.task_id,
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
            output.json(payload)
        else:
            output.info(report.summary())
            for result in report.results:
                status = "ok" if result.matched else "MISMATCH"
                rt = "round-trip ok" if result.round_trip_ok else "round-trip FAIL"
                output.info(
                    f"  {result.path}: {status} ({rt}) — {result.message}"
                )
                if not result.matched:
                    output.error(f"    claimed: {result.claimed_diff!r}")
                    output.error(f"    actual:  {result.actual_diff!r}")

        return 0 if report.all_matched else 1
    finally:
        store.close()


def main() -> None:
    """Entry point for the mcpeanut validate CLI subcommand."""
    argv = sys.argv[1:]
    if not argv or argv[0] in ("--help", "-h"):
        parser = build_validate_parser()
        parser.print_help()
        sys.exit(0)

    exit_code = run_validate_command(argv)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
