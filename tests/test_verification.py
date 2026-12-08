"""Tests for the verification engine (MC-005)."""

from __future__ import annotations

import sys

import pytest

from mcpeanut.verification import (
    CheckResult,
    RepairPolicy,
    SubprocessCommandRunner,
    TaskReview,
    VerificationCheck,
    VerificationEngine,
    VerificationError,
    VerificationReport,
)


# ---------------------------------------------------------------------------
# VerificationCheck validation
# ---------------------------------------------------------------------------


def test_check_requires_non_empty_name():
    with pytest.raises(VerificationError):
        VerificationCheck(name="   ", command=["true"])


def test_check_requires_non_empty_command():
    with pytest.raises(VerificationError):
        VerificationCheck(name="lint", command=[])


def test_check_rejects_empty_argument():
    with pytest.raises(VerificationError):
        VerificationCheck(name="lint", command=["ruff", "   "])


def test_check_rejects_empty_working_dir():
    with pytest.raises(VerificationError):
        VerificationCheck(name="lint", command=["true"], working_dir="")


def test_check_rejects_non_positive_timeout():
    with pytest.raises(VerificationError):
        VerificationCheck(name="lint", command=["true"], timeout_seconds=0)


def test_check_accepts_valid_configuration():
    check = VerificationCheck(name="lint", command=["ruff", "check"], working_dir=".")
    assert check.name == "lint"
    assert check.command == ["ruff", "check"]


# ---------------------------------------------------------------------------
# CheckResult / VerificationReport
# ---------------------------------------------------------------------------


def _result(name: str, passed: bool, output: str = "") -> CheckResult:
    return CheckResult(
        name=name,
        command=["x"],
        working_dir=".",
        passed=passed,
        output=output,
        duration=0.1,
    )


def test_check_result_status():
    assert _result("a", True).status == "passed"
    assert _result("b", False).status == "failed"


def test_report_overall_passed_true():
    report = VerificationReport(checks=[_result("a", True), _result("b", True)])
    assert report.overall_passed is True
    assert report.total_checks == 2
    assert report.failed_checks == []


def test_report_overall_passed_false():
    report = VerificationReport(checks=[_result("a", True), _result("b", False, "boom")])
    assert report.overall_passed is False
    assert [c.name for c in report.failed_checks] == ["b"]
    assert "boom" in report.summary_output


def test_report_empty_passes_vacuously():
    report = VerificationReport(checks=[])
    assert report.overall_passed is True
    assert report.total_checks == 0


# ---------------------------------------------------------------------------
# RepairPolicy
# ---------------------------------------------------------------------------


def test_repair_policy_validates_max_attempts():
    with pytest.raises(VerificationError):
        RepairPolicy(max_attempts=0)


def test_repair_policy_validates_initial_delay():
    with pytest.raises(VerificationError):
        RepairPolicy(initial_delay=-1)


def test_repair_policy_validates_backoff_factor():
    with pytest.raises(VerificationError):
        RepairPolicy(backoff_factor=0.5)


def test_repair_policy_delay_is_exponential_and_capped():
    policy = RepairPolicy(
        max_attempts=5, initial_delay=2, backoff_factor=3, max_delay=10
    )
    assert policy.delay_for_attempt(1) == 2
    assert policy.delay_for_attempt(2) == 6
    assert policy.delay_for_attempt(3) == 10  # capped from 18


def test_repair_policy_delay_rejects_zero_attempt():
    policy = RepairPolicy()
    with pytest.raises(VerificationError):
        policy.delay_for_attempt(0)


# ---------------------------------------------------------------------------
# SubprocessCommandRunner
# ---------------------------------------------------------------------------


def test_subprocess_runner_passes_on_zero_exit():
    runner = SubprocessCommandRunner()
    check = VerificationCheck(
        name="python-version",
        command=[sys.executable, "-c", "print('ok')"],
        working_dir=".",
    )
    result = runner.run(check)
    assert result.passed is True
    assert "ok" in result.output


def test_subprocess_runner_fails_on_nonzero_exit():
    runner = SubprocessCommandRunner()
    check = VerificationCheck(
        name="fail",
        command=[sys.executable, "-c", "raise SystemExit(3)"],
        working_dir=".",
    )
    result = runner.run(check)
    assert result.passed is False


def test_subprocess_runner_handles_missing_executable():
    runner = SubprocessCommandRunner()
    check = VerificationCheck(
        name="missing",
        command=["definitely-not-a-real-executable-xyz"],
        working_dir=".",
    )
    result = runner.run(check)
    assert result.passed is False


def test_subprocess_runner_rejects_non_positive_timeout():
    with pytest.raises(ValueError):
        SubprocessCommandRunner(timeout_seconds=0)


# ---------------------------------------------------------------------------
# VerificationEngine
# ---------------------------------------------------------------------------


class _SequenceRunner:
    """Returns pre-programmed pass/fail outcomes, one per run() call."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def run(self, check):
        idx = min(self.calls, len(self.outcomes) - 1)
        passed = self.outcomes[idx]
        self.calls += 1
        return CheckResult(
            name=check.name,
            command=list(check.command),
            working_dir=check.working_dir,
            passed=passed,
            output="" if passed else "failure",
            duration=0.0,
        )


def test_engine_run_returns_report():
    engine = VerificationEngine(_SequenceRunner([True, True]))
    report = engine.run([VerificationCheck(name="a", command=["true"])])
    assert report.overall_passed is True
    assert report.total_checks == 1


def test_engine_run_until_pass_retries_after_failure():
    delays = []
    runner = _SequenceRunner([False, True])
    engine = VerificationEngine(
        runner,
        policy=RepairPolicy(max_attempts=3, initial_delay=0.5, backoff_factor=2),
        sleeper=delays.append,
    )
    report = engine.run_until_pass(
        [VerificationCheck(name="a", command=["true"])],
        repair=lambda: None,
    )
    assert report.overall_passed is True
    assert runner.calls == 2
    assert delays == [0.5]


def test_engine_run_until_pass_stops_without_repair_callback():
    runner = _SequenceRunner([False, True])
    engine = VerificationEngine(runner, policy=RepairPolicy(max_attempts=3))
    report = engine.run_until_pass([VerificationCheck(name="a", command=["true"])])
    assert report.overall_passed is False
    assert runner.calls == 1


def test_engine_run_until_pass_exhausts_attempts():
    delays = []
    runner = _SequenceRunner([False, False, False])
    engine = VerificationEngine(
        runner,
       policy=RepairPolicy(max_attempts=3, initial_delay=1, backoff_factor=2, max_delay=10),
        sleeper=delays.append,
    )
    report = engine.run_until_pass(
        [VerificationCheck(name="a", command=["true"])],
        repair=lambda: None,
    )
    assert report.overall_passed is False
    assert runner.calls == 3
    assert delays == [1, 2]


def test_engine_review_lists_pass_and_failure_names():
    engine = VerificationEngine(_SequenceRunner([True]))
    report = VerificationReport(
        checks=[_result("lint", True), _result("tests", False, "boom")]
    )
    review = engine.review("task_42", report)
    assert isinstance(review, TaskReview)
    assert review.task_id == "task_42"
    assert review.overall_passed is False
    assert review.passed_check_names == ["lint"]
    assert review.failed_check_names == ["tests"]


def test_engine_review_aggregates_output():
    report = VerificationReport(
        checks=[_result("lint", False, "line 1 error"), _result("tests", True)]
    )
    assert "line 1 error" in report.summary_output