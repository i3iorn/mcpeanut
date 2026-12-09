"""Command execution for verification checks.

Runs shell-free commands via subprocess.run. Outputs are captured verbatim;
exit codes drive pass/fail decisions.
"""

from __future__ import annotations

import subprocess
import time
from typing import Protocol, runtime_checkable

from mcpeanut.coding.state import TaskStateStore
from mcpeanut.validation import (
    DiffValidationCheck,
    ValidationReport,
    validate_task,
)
from mcpeanut.versioning import VersionStore
from .models import CheckResult, VerificationCheck


@runtime_checkable
class CommandRunner(Protocol):
    """Execute a verification check and return a CheckResult."""

    def run(self, check: VerificationCheck) -> CheckResult: ...


class SubprocessCommandRunner:
    """Concrete `CommandRunner` backed by `subprocess.run`.

    Every argument list is executed directly — never through a shell — so
    no shell metacharacters are evaluated. ``timeout_seconds`` caps each
    invocation; exceeding it yields a failed CheckResult rather than
    blocking forever.
    """

    def __init__(self, timeout_seconds: float = 120.0) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        self.timeout_seconds = timeout_seconds

    def run(self, check: VerificationCheck) -> CheckResult:
        cmd = check.command
        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                cwd=check.working_dir,
            )
            duration = time.monotonic() - start
            output = ""
            if proc.stdout:
                output += proc.stdout
            if proc.stderr:
                output += proc.stderr

            return CheckResult(
                name=check.name,
                command=list(cmd),
                working_dir=check.working_dir,
                passed=proc.returncode == 0,
                output=output,
                duration=duration,
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - start
            return CheckResult(
                name=check.name,
                command=list(cmd),
                working_dir=check.working_dir,
                passed=False,
                output=exc.output or "",
                duration=duration,
            )
        except OSError as exc:
            duration = time.monotonic() - start
            return CheckResult(
                name=check.name,
                command=list(cmd),
                working_dir=check.working_dir,
                passed=False,
                output=str(exc),
                duration=duration,
            )


class ValidationRunner:
    """A :class:`CommandRunner` that also executes :class:`DiffValidationCheck`.

    Subprocess checks are delegated to an underlying
    :class:`SubprocessCommandRunner`; :class:`DiffValidationCheck` instances
    are executed by diffing the task's applied patches against their claimed
    diffs (via :func:`mcpeanut.validation.validate_task`) instead of running
    a command.
    """

    def __init__(
        self,
        subprocess_runner: SubprocessCommandRunner,
        task_store: TaskStateStore,
        version_store: VersionStore,
        workspace: str = ".",
    ) -> None:
        self._subprocess = subprocess_runner
        self._task_store = task_store
        self._version_store = version_store
        self._workspace = workspace

    def run(self, check: VerificationCheck) -> CheckResult:
        if isinstance(check, DiffValidationCheck):
            return self._run_validation(check)
        return self._subprocess.run(check)

    def _run_validation(self, check: DiffValidationCheck) -> CheckResult:
        task = self._task_store.load_task(check.task_id)
        if task is None:
            return CheckResult(
                name=check.name,
                command=list(check.command),
                working_dir=check.working_dir,
                passed=False,
                output=f"task {check.task_id!r} not found",
                duration=0.0,
            )

        results = validate_task(
            task, store=self._version_store, workspace=self._workspace
        )
        report = ValidationReport(task_id=task.task_id, results=tuple(results))

        output = report.summary()
        if not report.all_matched:
            for result in report.failed_results:
                output += (
                    f"\n{result.path}: {result.message}"
                    f"\n  claimed: {result.claimed_diff!r}"
                    f"\n  actual:  {result.actual_diff!r}"
                )

        return CheckResult(
            name=check.name,
            command=list(check.command),
            working_dir=check.working_dir,
            passed=report.all_matched,
            output=output,
            duration=0.0,
        )