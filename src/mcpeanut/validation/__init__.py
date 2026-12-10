"""Validation utilities for agent-harness output.

The :mod:`mcpeanut.validation` package lets you check whether code the
language model actually produced matches the change it claimed to make:

    - compute a unified diff between an original file and the modified file
    - compare that actual diff against the diff the LLM claimed
      (``PatchRecord.diff`` from a coding-task step)
    - round-trip check: apply the claimed diff to the original and confirm
      it reproduces the modified file
    - recover originals from the pre-step snapshots kept by
      :class:`mcpeanut.versioning.VersionStore`

This is a *structural* check: it verifies the change that landed is the
change that was described. It does not judge whether the change is correct
for the task — that is what the verification engine
(:mod:`mcpeanut.verification`) and human review are for.
"""

from .diff_validator import (
    DiffValidationCheck,
    DiffValidationResult,
    ValidationReport,
    apply_unified_diff,
    compute_unified_diff,
    normalize_diff,
    read_original_from_snapshot,
    validate_patch,
    validate_task,
)
from .protocols import PatchLike, PlanStepLike, TaskLike
from .accuracy import (
    AccuracyCheckResult,
    AccuracyReport,
    AccuracySuite,
    check_consistency,
    check_citation_grounding,
    check_diff_validation,
    check_lint_typecheck,
    check_regression,
    check_scope_containment,
    check_success_criteria,
    check_symbol_resolution,
    check_ast_semantic,
    run_tests,
)

__all__ = [
    "PatchLike",
    "PlanStepLike",
    "TaskLike",
    "DiffValidationCheck",
    "DiffValidationResult",
    "ValidationReport",
    "AccuracyCheckResult",
    "AccuracyReport",
    "AccuracySuite",
    "apply_unified_diff",
    "compute_unified_diff",
    "normalize_diff",
    "read_original_from_snapshot",
    "validate_patch",
    "validate_task",
    "check_consistency",
    "check_citation_grounding",
    "check_diff_validation",
    "check_lint_typecheck",
    "check_regression",
    "check_scope_containment",
    "check_success_criteria",
    "check_symbol_resolution",
    "check_ast_semantic",
    "run_tests",
]
