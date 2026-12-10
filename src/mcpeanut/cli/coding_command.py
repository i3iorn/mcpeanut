"""`mcpeanut coding` subcommand — run a coding task with repository search, plan execution, and verification.

Usage::
    mcpeanut coding "Fix the parsing bug in src/utils.py"
    mcpeanut coding "Implement a quicksort function" --workspace /path/to/repo
    mcpeanut coding "Refactor the auth module" --indexer db.sqlite3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from mcpeanut.coding import (
    NullPatchHandler,
    TaskStateStore,
    execute_task,
)
from mcpeanut.coding.error_guards import check_python_syntax
from mcpeanut.coding.models import TaskStatus
from peanut_logging import get_logger
from mcpeanut.console.output import output
from peanut_repository import RepositoryIndexer
from mcpeanut.validation import DiffValidationCheck
from mcpeanut.verification import (
    VerificationEngine,
    SubprocessCommandRunner,
    ValidationRunner,
)
from mcpeanut.versioning import VersionStore

_logger = get_logger("cli.coding_command")


def build_coding_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcpeanut coding",
        description=(
            "Run a coding task: extract requirements, investigate repository,\n"
            "build a plan, execute patches, verify output, and report findings."
        ),
    )
    parser.add_argument(
        "request",
        help="The user request / coding task description.",
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Path to the repository/workspace to investigate (default: current directory).",
    )
    parser.add_argument(
        "--indexer-db",
        default=None,
        help="Path to SQLite indexer database (created if not provided).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10,
        help="Maximum number of plan steps to generate (default: 10).",
    )
    parser.add_argument(
        "--max-findings",
        type=int,
        default=50,
        help="Maximum number of investigation findings to collect (default: 50).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=False,
        help="Run verification checks after patch execution.",
    )
    parser.add_argument(
        "--check-syntax",
        action="store_true",
        default=True,
        help="Run Python syntax checks on patched files (default: enabled).",
    )
    parser.add_argument(
        "--no-check-syntax",
        action="store_false",
        dest="check_syntax",
        help="Disable Python syntax checks on patched files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after N investigation findings.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        default=False,
        help="When the daemon is running, block until the task reaches "
        "a terminal state (COMPLETED or FAILED). Default: return the "
        "task id immediately (--nowait behavior).",
    )
    parser.add_argument(
        "--nowait",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )
    return parser


def run_coding_command(argv: List[str]) -> int:
    """Handle `mcpeanut coding ...`. Returns the process exit code."""
    parser = build_coding_parser()
    args = parser.parse_args(argv)

    workspace = Path(args.workspace).resolve()

    # ---------------------------------------------------
    # 1. Setup: task store, indexer, verification engine
    # ---------------------------------------------------
    db_path = args.indexer_db or str(workspace / "mcpeanut_coding.db")
    store = TaskStateStore(db_path)

    indexer = None
    if args.indexer_db is not None or args.workspace != ".":
        indexer = RepositoryIndexer(args.indexer_db or str(workspace / "repo-index.db"))

    # Verification engine (only if --verify is set)
    verification_engine: Optional[VerificationEngine] = None
    version_store: Optional[VersionStore] = None
    if args.verify:
        version_store = VersionStore()
        runner = ValidationRunner(
            subprocess_runner=SubprocessCommandRunner(),
            task_store=store,
            version_store=version_store,
            workspace=str(workspace),
        )
        verification_engine = VerificationEngine(runner=runner)

    # ---------------------------------------------------
    # 2. Create and run the CodingEngine (shared core logic)
    # ---------------------------------------------------
    try:
        final_state = execute_task(
            prompt=args.request,
            workspace=str(workspace),
            state_store=store,
            version_store=version_store,
            patch_handler=NullPatchHandler(),
            max_plan_steps=args.max_steps,
            indexer=indexer,
            max_findings=args.max_findings,
        )

        # ---------------------------------------------------
        # 3. Post-run: syntax checks on findings (MC-006)
        # ---------------------------------------------------
        if args.check_syntax and final_state.findings:
            for finding in final_state.findings:
                guard = check_python_syntax(finding.file_path)
                if guard is not None:
                    output.error(
                        f"Syntax error in {finding.file_path}: {guard}"
                    )

        # ---------------------------------------------------
        # 4. Summary
        # ---------------------------------------------------
        status = final_state.status
        output.success(
            f"Coding task '{args.request[:60]}{'...' if len(args.request) > 60 else ''}' completed."
        )
        output.verbosity(1, f"  Status: {status}")
        output.verbosity(1, f"  Steps: {len(final_state.steps) if final_state.steps else 0}")
        output.verbosity(1, f"  Patches: {len(final_state.patches) if final_state.patches else 0}")
        output.verbosity(1, f"  Findings: {len(final_state.findings) if final_state.findings else 0}")

        if verification_engine is not None and version_store is not None:
            check = DiffValidationCheck(
                task_id=final_state.task_id,
                name=f"diff-validation:{final_state.task_id}",
                command=["mcpeanut", "validate", final_state.task_id],
                working_dir=str(workspace),
            )
            vreport = verification_engine.run([check])
            if vreport.overall_passed:
                output.info("\nVerification: diff validation passed.")
            else:
                output.error("\nVerification: diff validation failed.")
                output.error(vreport.summary_output)

        # Return 0 for success, 1 if task failed
        return 0 if status == TaskStatus.COMPLETED else 1

    except Exception as exc:
        _logger.exception("Coding command failed")
        output.error(f"Error: {exc}")
        return 1
    finally:
        store.close()
        if indexer is not None:
            indexer.close()


def main() -> None:
    """Entry point for the mcpeanut coding CLI subcommand."""
    argv = sys.argv[1:]
    if not argv or argv[0] in ("--help", "-h"):
        parser = build_coding_parser()
        parser.print_help()
        sys.exit(0)

    exit_code = run_coding_command(argv)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
