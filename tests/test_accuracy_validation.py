"""Tests for mcpeanut.validation.accuracy checkers (items 1-9)."""

from __future__ import annotations

from typing import Optional

from mcpeanut.coding.models import PatchRecord, PlanStep
from mcpeanut.validation import compute_unified_diff
from mcpeanut.validation.accuracy import (
    AccuracySuite,
    check_ast_semantic,
    check_consistency,
    check_citation_grounding,
    check_diff_validation,
    check_lint_typecheck,
    check_regression,
    check_scope_containment,
    check_success_criteria,
    check_symbol_resolution,
    run_tests,
)


# ---------------------------------------------------------------------------
# 1. Success criteria
# ---------------------------------------------------------------------------


def test_success_criteria_empty_passes():
    step = PlanStep(step_id="s1", description="d", files=["a.py"], success_criteria=[])
    result = check_success_criteria(
        step, original="x = 1\n", modified="x = 2\n", path="a.py"
    )
    assert result.passed is True
    assert result.checker == "success-criteria"


def test_success_criteria_met():
    step = PlanStep(
        step_id="s1",
        description="add a constant",
        files=["a.py"],
        success_criteria=["MAX_RETRIES"],
    )
    result = check_success_criteria(
        step,
        original="x = 1\n",
        modified="MAX_RETRIES = 5\nx = 1\n",
        path="a.py",
    )
    assert result.passed is True


def test_success_criteria_not_met():
    step = PlanStep(
        step_id="s1",
        description="add a constant",
        files=["a.py"],
        success_criteria=["define MAX_RETRIES"],
    )
    result = check_success_criteria(
        step, original="x = 1\n", modified="x = 2\n", path="a.py"
    )
    assert result.passed is False
    assert "missing tokens" in result.detail


# ---------------------------------------------------------------------------
# 2. Regression guard
# ---------------------------------------------------------------------------


def test_regression_no_regression():
    result = check_regression(
        test_command=["pytest"],
        workdir=".",
        before_passed=True,
        after_passed=True,
    )
    assert result.passed is True


def test_regression_detected():
    result = check_regression(
        test_command=["pytest"],
        workdir=".",
        before_passed=True,
        after_passed=False,
        before_output="1 passed",
        after_output="1 failed",
    )
    assert result.passed is False
    assert "regression" in result.detail.lower()


def test_regression_was_already_failing():
    result = check_regression(
        test_command=["pytest"],
        workdir=".",
        before_passed=False,
        after_passed=False,
    )
    assert result.passed is True


# ---------------------------------------------------------------------------
# 3. Citation grounding
# ---------------------------------------------------------------------------


def test_citation_grounding_no_citations_passes():
    step = PlanStep(step_id="s1", description="fix bug", files=["a.py"])
    result = check_citation_grounding(step, original="x = 1\n", path="a.py")
    assert result.passed is True


def test_citation_grounding_grounded():
    step = PlanStep(
        step_id="s1",
        description="change line 1 of a.py",
        files=["a.py"],
    )
    result = check_citation_grounding(
        step, original="x = 1\ny = 2\n", path="a.py"
    )
    assert result.passed is True


def test_citation_grounding_out_of_range():
    step = PlanStep(
        step_id="s1",
        description="change a.py:99",
        files=["a.py"],
    )
    result = check_citation_grounding(
        step, original="x = 1\n", path="a.py"
    )
    assert result.passed is False
    assert "out of range" in result.detail


# ---------------------------------------------------------------------------
# 4. Scope containment
# ---------------------------------------------------------------------------


def test_scope_containment_within_files():
    patch = PatchRecord(
        patch_id="p1", path="a.py", diff="+x\n", step_id="s1", applied_at=1.0
    )
    step = PlanStep(step_id="s1", description="d", files=["a.py"])
    result = check_scope_containment(patch, step=step)
    assert result.passed is True


def test_scope_containment_outside_files():
    patch = PatchRecord(
        patch_id="p1", path="b.py", diff="+x\n", step_id="s1", applied_at=1.0
    )
    step = PlanStep(step_id="s1", description="d", files=["a.py"])
    result = check_scope_containment(patch, step=step)
    assert result.passed is False
    assert "b.py" in result.detail


# ---------------------------------------------------------------------------
# 5. AST semantic diff
# ---------------------------------------------------------------------------


def test_ast_semantic_preserved():
    original = "def foo():\n    return 1\n"
    modified = "def foo():\n    return 2\n"
    result = check_ast_semantic(
        original=original, modified=modified, path="a.py"
    )
    assert result.passed is True


def test_ast_semantic_removed():
    original = "def foo():\n    return 1\n\ndef bar():\n    return 2\n"
    modified = "def foo():\n    return 1\n"
    result = check_ast_semantic(
        original=original, modified=modified, path="a.py"
    )
    assert result.passed is False
    assert "removed" in result.detail


def test_ast_semantic_added():
    original = "def foo():\n    return 1\n"
    modified = "def foo():\n    return 1\n\ndef bar():\n    return 2\n"
    result = check_ast_semantic(
        original=original, modified=modified, path="a.py"
    )
    assert result.passed is False
    assert "added" in result.detail


# ---------------------------------------------------------------------------
# 6. Consistency
# ---------------------------------------------------------------------------


def test_consistency_converged():
    def apply_fn(workdir: str) -> Optional[str]:
        return "+x = 2\n"

    result = check_consistency(
        apply_fn=apply_fn, workdir=".", samples=3
    )
    assert result.passed is True


def test_consistency_diverged():
    calls = 0

    def apply_fn(workdir: str) -> Optional[str]:
        nonlocal calls
        calls += 1
        return f"+x = {calls}\n"

    result = check_consistency(
        apply_fn=apply_fn, workdir=".", samples=3
    )
    assert result.passed is False
    assert "distinct" in result.detail


def test_consistency_skip_when_fewer_than_2():
    result = check_consistency(
        apply_fn=lambda wd: "+x\n", workdir=".", samples=1
    )
    assert result.passed is True


# ---------------------------------------------------------------------------
# 7. Symbol resolution
# ---------------------------------------------------------------------------


def test_symbol_resolution_all_defined():
    modified = "import os\n\ndef foo():\n    return os.path.join('a', 'b')\n"
    result = check_symbol_resolution(modified=modified, path="a.py")
    assert result.passed is True


def test_symbol_resolution_undefined():
    modified = "def foo():\n    return undefined_name\n"
    result = check_symbol_resolution(modified=modified, path="a.py")
    assert result.passed is False
    assert "undefined_name" in result.detail


# ---------------------------------------------------------------------------
# 9. Lint/typecheck
# ---------------------------------------------------------------------------


def test_lint_typecheck_clean():
    import tempfile, os
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write("x = 1\n")
        path = f.name
    try:
        result = check_lint_typecheck(path=path)
        assert result.passed is True
    finally:
        os.unlink(path)


def test_lint_typecheck_syntax_error():
    import tempfile, os
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write("x =\n")
        path = f.name
    try:
        result = check_lint_typecheck(path=path)
        assert result.passed is False
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# 8. Diff validation (re-exported)
# ---------------------------------------------------------------------------


def test_diff_validation_matches():
    original = "x = 1\n"
    modified = "x = 2\n"
    claimed = compute_unified_diff(original, modified, path="a.py")
    patch = PatchRecord(
        patch_id="p1", path="a.py", diff=claimed, step_id="s1", applied_at=1.0
    )
    result = check_diff_validation(
        patch, original=original, modified=modified, path="a.py"
    )
    assert result.passed is True


def test_diff_validation_mismatch():
    patch = PatchRecord(
        patch_id="p1", path="a.py", diff="+x = 99\n", step_id="s1", applied_at=1.0
    )
    result = check_diff_validation(
        patch, original="x = 1\n", modified="x = 2\n", path="a.py"
    )
    assert result.passed is False


# ---------------------------------------------------------------------------
# AccuracySuite
# ---------------------------------------------------------------------------


def test_accuracy_suite_all_pass():
    step = PlanStep(
        step_id="s1", description="update a.py", files=["a.py"], success_criteria=[]
    )
    claimed = compute_unified_diff("x = 1\n", "x = 2\n", path="a.py")
    patch = PatchRecord(
        patch_id="p1", path="a.py", diff=claimed, step_id="s1", applied_at=1.0
    )
    original = "x = 1\n"
    modified = "x = 2\n"
    suite = AccuracySuite(enable_consistency=False, enable_regression=False)
    report = suite.check_step(
        step=step, patch=patch, original=original, modified=modified
    )
    assert report.passed is True


def test_accuracy_suite_scope_failure():
    step = PlanStep(
        step_id="s1", description="update a.py", files=["a.py"]
    )
    claimed = compute_unified_diff("y = 1\n", "y = 2\n", path="b.py")
    patch = PatchRecord(
        patch_id="p1", path="b.py", diff=claimed, step_id="s1", applied_at=1.0
    )
    suite = AccuracySuite(enable_consistency=False, enable_regression=False)
    report = suite.check_step(
        step=step, patch=patch, original="y = 1\n", modified="y = 2\n"
    )
    assert report.passed is False
    names = [f.name for f in report.failures]
    assert "scope-containment" in names


def test_accuracy_suite_summary():
    step = PlanStep(step_id="s1", description="d", files=[])
    patch = PatchRecord(
        patch_id="p1", path="a.py", diff="+x\n", step_id="s1", applied_at=1.0
    )
    suite = AccuracySuite(enable_consistency=False, enable_regression=False)
    report = suite.check_step(
        step=step, patch=patch, original="x = 1\n", modified="x = 2\n"
    )
    assert "s1" in report.summary()


def test_run_tests_command_not_found():
    passed, output = run_tests(["definitely-not-a-real-cmd-xyz"], workdir=".")
    assert passed is False
