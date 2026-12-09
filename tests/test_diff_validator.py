"""Tests for mcpeanut.validation — validating applied patches against claimed diffs."""

from __future__ import annotations

from mcpeanut.coding.models import (
    PatchRecord,
    TaskRequirements,
    TaskState,
    TaskStatus,
)
from mcpeanut.validation import (
    DiffValidationCheck,
    DiffValidationResult,
    ValidationReport,
    apply_unified_diff,
    validate_patch,
    validate_task,
)
from mcpeanut.validation.diff_validator import compute_unified_diff, normalize_diff
from mcpeanut.versioning import VersionStore


def _make_patch(path: str, diff: str, step_id: str = "step_1") -> PatchRecord:
    return PatchRecord(
        patch_id=f"patch_{step_id}",
        path=path,
        diff=diff,
        step_id=step_id,
        applied_at=1.0,
    )


def _make_task(
    workspace: str,
    patches: list,
    version_ids: list[dict] | None = None,
) -> TaskState:
    requirements = TaskRequirements(desired_outcome="x", scope="x")
    task = TaskState(
        task_id="task_1",
        request="r",
        workspace=workspace,
        requirements=requirements,
        status=TaskStatus.COMPLETED,
        patches=list(patches),
    )
    if version_ids is not None:
        task._version_ids = version_ids  # type: ignore[attr-defined]
    return task


def test_compute_unified_diff_identical_files_is_empty():
    assert compute_unified_diff("x = 1\n", "x = 1\n", path="a.py") == ""


def test_compute_unified_diff_shows_change():
    original = "x = 1\n"
    modified = "x = 2\n"
    diff = compute_unified_diff(original, modified, path="a.py")
    assert "--- a/a.py" in diff
    assert "+++ b/a.py" in diff
    assert "-x = 1" in diff
    assert "+x = 2" in diff


def test_normalize_diff_strips_trailing_whitespace():
    assert normalize_diff("  line  \n   \n  other  \n") == "  line\n\n  other"


def test_validate_patch_matches_when_diffs_equal():
    original = "x = 1\n"
    modified = "x = 2\n"
    claimed = compute_unified_diff(original, modified, path="a.py")
    patch = _make_patch("a.py", claimed)
    result = validate_patch(patch, original=original, modified=modified)
    assert isinstance(result, DiffValidationResult)
    assert result.matched is True
    assert result.path == "a.py"
    assert result.message == "applied diff matches claimed diff for a.py"


def test_validate_patch_mismatch_when_diffs_differ():
    patch = _make_patch("a.py", "+x = 99\n")
    result = validate_patch(patch, original="x = 1\n", modified="x = 2\n")
    assert result.matched is False
    assert result.actual_diff != ""
    assert result.claimed_diff == "+x = 99\n"
    assert "differs" in result.message


def test_validate_patch_no_change_claimed_empty_matches_identical_files():
    patch = _make_patch("a.py", "")
    result = validate_patch(patch, original="x = 1\n", modified="x = 1\n")
    assert result.matched is True


def test_validate_task_end_to_end_with_snapshot(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    target = workspace / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")

    versions_dir = tmp_path / ".versions"
    store = VersionStore(versions_dir)

    patch = _make_patch("a.py", compute_unified_diff("x = 1\n", "x = 2\n", path="a.py"))

    # Snapshot the original, then apply the change (as the coding engine does).
    version_id = store.save_snapshot(["a.py"], "before step_1", project_root=workspace)
    target.write_text("x = 2\n", encoding="utf-8")

    task = _make_task(
        workspace=str(workspace),
        patches=[patch],
        version_ids=[
            {"step_id": "step_1", "version_id": version_id, "files": ["a.py"]}
        ],
    )

    results = validate_task(task, store=store, workspace=str(workspace))
    assert len(results) == 1
    assert results[0].matched is True
    assert results[0].path == "a.py"


def test_validate_task_mismatch_detected(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    target = workspace / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")

    store = VersionStore(tmp_path / ".versions")
    version_id = store.save_snapshot(["a.py"], "before", project_root=workspace)
    # A *different* change landed than claimed.
    target.write_text("x = 99\n", encoding="utf-8")

    patch = _make_patch(
        "a.py", compute_unified_diff("x = 1\n", "x = 2\n", path="a.py")
    )
    task = _make_task(
        workspace=str(workspace),
        patches=[patch],
        version_ids=[
            {"step_id": "step_1", "version_id": version_id, "files": ["a.py"]}
        ],
    )

    results = validate_task(task, store=store, workspace=str(workspace))
    assert len(results) == 1
    assert results[0].matched is False
    assert results[0].claimed_diff.strip() != ""
    assert results[0].actual_diff.strip() != ""


def test_validate_task_missing_snapshot_reports_failure(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "a.py").write_text("x = 1\n", encoding="utf-8")

    patch = _make_patch("a.py", "+x = 2\n")
    task = _make_task(workspace=str(workspace), patches=[patch])

    results = validate_task(task, store=VersionStore(tmp_path / ".versions"), workspace=str(workspace))
    assert len(results) == 1
    assert results[0].matched is False
    assert "no pre-step snapshot" in results[0].message


def test_validation_report_aggregates():
    passed = DiffValidationResult(
        patch_id="p1", step_id="s1", path="a.py", matched=True,
        actual_diff="+x\n", claimed_diff="+x\n",
    )
    failed = DiffValidationResult(
        patch_id="p2", step_id="s2", path="b.py", matched=False,
        actual_diff="+y\n", claimed_diff="+z\n",
    )
    report = ValidationReport(task_id="task_1", results=(passed, failed))
    assert report.total == 2
    assert report.matched_count == 1
    assert report.failed_count == 1
    assert report.all_matched is False
    assert len(report.failed_results) == 1
    assert report.failed_results[0].path == "b.py"
    assert "1/2" in report.summary()


def test_validation_report_empty_passes_vacuously():
    report = ValidationReport(task_id="task_1", results=())
    assert report.all_matched is True
    assert report.total == 0


# ---------------------------------------------------------------------------
# apply_unified_diff
# ---------------------------------------------------------------------------


def test_apply_unified_diff_adds_line():
    original = "x = 1\n"
    diff = compute_unified_diff(original, "x = 2\n", path="a.py")
    assert apply_unified_diff(diff, original) == "x = 2\n"


def test_apply_unified_diff_empty_returns_none():
    original = "x = 1\ny = 2\n"
    # no hunks -> cannot apply
    assert apply_unified_diff("", original) is None
    assert apply_unified_diff("\n", original) is None


def test_apply_unified_diff_context_mismatch_returns_none():
    original = "x = 1\n"
    # context line says "z = 1" but original is "x = 1"
    diff = """--- a/a.py
+++ b/a.py
@@ -1 +1 @@
 z = 1
+x = 2
"""
    assert apply_unified_diff(diff, original) is None


def test_apply_unified_diff_removal_mismatch_returns_none():
    original = "x = 9\n"
    diff = """--- a/a.py
+++ b/a.py
@@ -1 +1 @@
-x = 1
+x = 2
"""
    assert apply_unified_diff(diff, original) is None


def test_apply_unified_diff_removes_and_adds():
    original = "a = 1\nb = 2\nc = 3\n"
    modified = "a = 1\nb = 99\nc = 3\n"
    diff = compute_unified_diff(original, modified, path="a.py")
    assert apply_unified_diff(diff, original) == modified


# ---------------------------------------------------------------------------
# validate_patch round-trip
# ---------------------------------------------------------------------------


def test_validate_patch_round_trip_ok():
    original = "x = 1\n"
    modified = "x = 2\n"
    claimed = compute_unified_diff(original, modified, path="a.py")
    patch = _make_patch("a.py", claimed)
    result = validate_patch(patch, original=original, modified=modified)
    assert result.matched is True
    assert result.round_trip_ok is True
    assert result.round_trip_result == modified


def test_validate_patch_round_trip_fails_when_claimed_does_not_apply():
    original = "x = 9\n"
    modified = "x = 9\n"
    # claimed diff transforms "x = 1" -> "x = 2", but original is "x = 9"
    claimed = compute_unified_diff("x = 1\n", "x = 2\n", path="a.py")
    patch = _make_patch("a.py", claimed)
    result = validate_patch(patch, original=original, modified=modified)
    assert result.matched is False
    assert result.round_trip_ok is False
    assert result.round_trip_result is None


def test_validate_patch_empty_claimed_no_round_trip():
    patch = _make_patch("a.py", "")
    result = validate_patch(patch, original="x = 1\n", modified="x = 1\n")
    assert result.matched is True
    assert result.round_trip_ok is False
    assert result.round_trip_result is None


# ---------------------------------------------------------------------------
# DiffValidationCheck
# ---------------------------------------------------------------------------


def test_diff_validation_check_shape():
    check = DiffValidationCheck(
        name="diff-validation:task_1",
        task_id="task_1",
        command=["mcpeanut", "validate", "task_1"],
    )
    assert check.name == "diff-validation:task_1"
    assert check.task_id == "task_1"
    assert check.timeout_seconds == 120.0

