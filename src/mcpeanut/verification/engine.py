"""Verification engine orchestrating checks, repair loops, and task review."""

from __future__ import annotations

import time
from typing import Callable, List, Optional

from .models import (
    RepairPolicy,
    TaskReview,
    VerificationCheck,
    VerificationReport,
)
from .runner import CommandRunner


class VerificationEngine:
    """Run a set of verification checks, optionally retry with a repair loop,
    and produce a task review.

    The engine is stateless and operates on a provided `CommandRunner`
    (typically `SubprocessCommandRunner`). All external effects (running
    commands, sleeping) are injected so the class is fully testable.
    """

    def __init__(
        self,
        runner: CommandRunner,
        *,
        policy: Optional[RepairPolicy] = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self.runner = runner
        self.policy = policy or RepairPolicy()
        self._sleeper = sleeper or time.sleep

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def run(self, checks: List[VerificationCheck]) -> VerificationReport:
        """Execute all checks once and return a VerificationReport."""

        results = [self.runner.run(check) for check in checks]
        return VerificationReport(checks=results)

    def run_until_pass(
        self,
        checks: List[VerificationCheck],
        *,
        policy: Optional[RepairPolicy] = None,
        repair: Optional[Callable[[], None]] = None,
    ) -> VerificationReport:
        """Run checks repeatedly until all pass or max attempts exhausted.

        Parameters:
            checks: verification checks to execute.
            policy: repair loop policy; uses the engine's default if None.
            repair: optional zero-argument callable invoked between attempts
                (after the backoff sleep) to mutate the workspace, re-generate
                patches, etc. If None, the loop stops after the first failure.

        Returns the final VerificationReport (passing or failing).
        """

        policy = policy or self.policy
        if policy.max_attempts < 1:
            raise ValueError("RepairPolicy.max_attempts must be at least 1.")

        last_report: VerificationReport | None = None

        for attempt in range(1, policy.max_attempts + 1):
            last_report = self.run(checks)
            if last_report.overall_passed:
                return last_report

            # Exhausted attempts or no repair callback -> stop.
            if attempt >= policy.max_attempts or repair is None:
                break

            # Wait with exponential backoff, then invoke repair.
            delay = policy.delay_for_attempt(attempt)
            self._sleeper(delay)
            repair()

        return last_report or VerificationReport(checks=[])

    def review(
        self,
        task_id: str,
        report: VerificationReport,
    ) -> TaskReview:
        """Produce a human-readable task review from a verification report."""

        passed = [c.name for c in report.checks if c.passed]
        failed = [c.name for c in report.checks if not c.passed]
        return TaskReview(
            task_id=task_id,
            overall_passed=report.overall_passed,
            passed_check_names=passed,
            failed_check_names=failed,
        )