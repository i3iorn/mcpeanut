"""Command execution for verification checks.

Runs shell-free commands via subprocess.run. Outputs are captured verbatim;
exit codes drive pass/fail decisions.
"""

from __future__ import annotations

import subprocess
import time
from typing import Protocol, runtime_checkable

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