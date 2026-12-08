"""Verification domain models.

These dataclasses describe checks, results, reports, and the repair loop
policy that the verification engine (MC-005) orchestrates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


# ---------------------------------------------------------------------------
# Status constants
# ---------------------------------------------------------------------------


class VerificationStatus:
    """Result of a verification run."""

    PASSED = "passed"
    FAILED = "failed"
    NOT_RUN = "not_run"


# ---------------------------------------------------------------------------
# A single verification check
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VerificationCheck:
    """One command that must exit cleanly for a task to be verified.

    Attributes:
        name: human-readable label for the check.
        command: argument list, executed directly (never through a shell).
        working_dir: directory in which the command runs.
        timeout_seconds: maximum wall-clock time for this check.
    """

    name: str
    command: List[str] = field(default_factory=list)
    working_dir: str = "."
    timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise VerificationError("VerificationCheck.name must not be empty.")
        if not self.command:
            raise VerificationError(
                f"Check {self.name!r} needs a non-empty command list."
            )
        for arg in self.command:
            if not isinstance(arg, str) or not arg.strip():
                raise VerificationError(
                    f"Check {self.name!r} has an invalid command argument: {arg!r}"
                )
        if not self.working_dir.strip():
            raise VerificationError(
                f"Check {self.name!r} needs a non-empty working_dir."
            )
        if self.timeout_seconds <= 0:
            raise VerificationError(
                f"Check {self.name!r} timeout_seconds must be positive."
            )


# ---------------------------------------------------------------------------
# Result of running one check
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of running one verification check command."""

    name: str
    command: List[str]
    working_dir: str
    passed: bool
    output: str
    duration: float

    @property
    def status(self) -> str:
        return VerificationStatus.PASSED if self.passed else VerificationStatus.FAILED


# ---------------------------------------------------------------------------
# Aggregate report
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Aggregate outcome across all checks in one verification run."""

    checks: List[CheckResult]

    @property
    def overall_passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def total_checks(self) -> int:
        return len(self.checks)

    @property
    def failed_checks(self) -> List[CheckResult]:
        return [check for check in self.checks if not check.passed]

    @property
    def summary_output(self) -> str:
        parts = []
        for check in self.failed_checks:
            if check.output.strip():
                parts.append(f"{check.name}:\n{check.output.strip()}")
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Repair policy (bounded loop with exponential backoff)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RepairPolicy:
    """Controls repair attempts and the delay between them.

    Attributes:
        max_attempts: total verification attempts, including the first one.
        initial_delay: base delay in seconds before the first repair attempt.
        backoff_factor: multiplier applied to the delay for each subsequent
            attempt (exponential backoff).
        max_delay: ceiling for any single delay, in seconds.
    """

    max_attempts: int = 3
    initial_delay: float = 1.0
    backoff_factor: float = 2.0
    max_delay: float = 30.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise VerificationError("RepairPolicy.max_attempts must be at least 1.")
        if self.initial_delay < 0:
            raise VerificationError("RepairPolicy.initial_delay must not be negative.")
        if self.backoff_factor < 1:
            raise VerificationError("RepairPolicy.backoff_factor must be >= 1.")
        if self.max_delay < 0:
            raise VerificationError("RepairPolicy.max_delay must not be negative.")

    def delay_for_attempt(self, attempt: int) -> float:
        """Delay in seconds before the repair for 1-based ``attempt``.

        ``attempt == 1`` is the first repair (after the initial failed
        verification), so it uses ``initial_delay``. The value grows
        exponentially and is clamped to ``max_delay``.
        """

        if attempt <= 0:
            raise VerificationError("Repair attempt indexes are 1-based.")
        delay = self.initial_delay * (self.backoff_factor ** (attempt - 1))
        return min(delay, self.max_delay)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class VerificationError(Exception):
    """Base exception for verification failures."""


class CheckError(VerificationError):
    """Raised when a check cannot be executed or is malformed."""


class VerificationTimeout(VerificationError):
    """Raised when a check exceeds its configured timeout."""


@dataclass(frozen=True, slots=True)
class TaskReview:
    """Review of a task's verification outcome.

    Attributes:
        task_id: the coding task identifier.
        overall_passed: True only when all configured verification checks passed.
        passed_check_names: ordered list of check names that passed.
        failed_check_names: ordered list of check names that failed.
    """

    task_id: str
    overall_passed: bool
    passed_check_names: List[str] = field(default_factory=list)
    failed_check_names: List[str] = field(default_factory=list)