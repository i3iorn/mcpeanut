"""Accuracy validation checkers for agent-harness output.

Implements items 1-9: success-criteria verification, regression guarding,
citation grounding, scope containment, AST semantic diff, multi-sample
consistency, symbol resolution, and lint/typecheck. Item 8
(deterministic-handler early-exit) already lives in the coding engine.

Each checker is independent and side-effect free where possible, taking
explicit inputs and returning an :class:`AccuracyCheckResult`. Compose
them with :class:`AccuracySuite`.
"""

from __future__ import annotations

import ast
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from mcpeanut.validation.protocols import PatchLike, PlanStepLike
from mcpeanut.validation.syntax import check_python_syntax
from mcpeanut.validation import (
    validate_patch,
)

_CITATION = re.compile(
    r"(?P<path>[A-Za-z0-9_./\\-]+\.[A-Za-z0-9]+):(?P<line>\d+)"
    r"(?:-(?P<end>\d+))?"
)


@dataclass(frozen=True, slots=True)
class AccuracyCheckResult:
    """Outcome of one accuracy check."""

    name: str
    passed: bool
    detail: str
    checker: str = "accuracy"


@dataclass(frozen=True, slots=True)
class AccuracyReport:
    """Aggregate outcome across all accuracy checkers for one step."""

    step_id: str
    results: tuple[AccuracyCheckResult, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def failures(self) -> List[AccuracyCheckResult]:
        return [r for r in self.results if not r.passed]

    def summary(self) -> str:
        status = "passed" if self.passed else "failed"
        return (
            f"Step {self.step_id}: {len(self.results) - len(self.failures)}/"
            f"{len(self.results)} accuracy checks passed ({status})."
        )


# ======================================================================
# 1. Success-criteria verification
# ======================================================================


def check_success_criteria(
    step: PlanStepLike,
    *,
    original: str,
    modified: str,
    path: str,
) -> AccuracyCheckResult:
    """Check each of the step's ``success_criteria`` against ``modified``.

    Heuristic: a criterion is satisfied if its significant tokens (words
    and symbol-like identifiers) appear in the modified file. Empty
    criteria lists pass vacuously.
    """
    if not step.success_criteria:
        return AccuracyCheckResult(
            name="success-criteria",
            passed=True,
            detail="no success criteria defined",
            checker="success-criteria",
        )

    modified_tokens = _tokens(modified)
    failures: List[str] = []
    for criterion in step.success_criteria:
        criterion_tokens = _tokens(criterion)
        missing = [t for t in criterion_tokens if t not in modified_tokens]
        if missing:
            failures.append(
                f"{criterion!r}: missing tokens {missing!r}"
            )

    if failures:
        return AccuracyCheckResult(
            name="success-criteria",
            passed=False,
            detail="; ".join(failures),
            checker="success-criteria",
        )
    return AccuracyCheckResult(
        name="success-criteria",
        passed=True,
        detail="all success criteria satisfied",
        checker="success-criteria",
    )


def _tokens(text: str) -> set[str]:
    return {
        t.lower()
        for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)
        if len(t) > 2
    }


# ======================================================================
# 2. Regression guard (before/after test run)
# ======================================================================


def check_regression(
    *,
    test_command: Sequence[str],
    workdir: str,
    before_passed: bool,
    after_passed: bool,
    before_output: str = "",
    after_output: str = "",
) -> AccuracyCheckResult:
    """Compare test outcomes before vs after the patch.

    Passes only when the after-state is at least as good as the
    before-state (no new failures).
    """
    regressed = before_passed and not after_passed
    if regressed:
        detail = (
            f"tests passed before ({before_output!r}) but failed after "
            f"({after_output!r}) — regression introduced"
        )
        return AccuracyCheckResult(
            name="regression-guard",
            passed=False,
            detail=detail,
            checker="regression-guard",
        )
    detail = (
        f"before={before_passed}, after={after_passed}"
        + (f" | {after_output}" if after_output else "")
    )
    return AccuracyCheckResult(
        name="regression-guard",
        passed=True,
        detail=detail,
        checker="regression-guard",
    )


def run_tests(
    test_command: Sequence[str],
    workdir: str,
    *,
    timeout: float = 60.0,
) -> tuple[bool, str]:
    """Run *test_command* in *workdir*, returning (passed, output)."""
    try:
        completed = subprocess.run(
            list(test_command),
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = (completed.stdout + "\n" + completed.stderr).strip()
        return completed.returncode == 0, output
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)


# ======================================================================
# 3. Citation grounding check
# ======================================================================


def check_citation_grounding(
    step: PlanStepLike,
    *,
    original: str,
    path: str,
) -> AccuracyCheckResult:
    """Verify cited ``file:line`` locations exist in ``original``.

    Parses ``path:line`` and ``path:line-end`` references from the step
    description and success criteria, and confirms the cited line range
    is present in the original file. Citations that point outside the
    file are failures.
    """
    text = step.description + " " + " ".join(step.success_criteria)
    citations = list(_CITATION.finditer(text))
    if not citations:
        return AccuracyCheckResult(
            name="citation-grounding",
            passed=True,
            detail="no citations found",
            checker="citation-grounding",
        )

    original_lines = original.splitlines()
    failures: List[str] = []
    for m in citations:
        cite_path = m.group("path")
        line = int(m.group("line"))
        end = int(m.group("end")) if m.group("end") else line
        if Path(cite_path).name != Path(path).name and cite_path != path:
            continue  # different file — not this checker's concern
        if line < 1 or end > len(original_lines):
            failures.append(
                f"{cite_path}:{line}-{end} out of range "
                f"(file has {len(original_lines)} lines)"
            )

    if failures:
        return AccuracyCheckResult(
            name="citation-grounding",
            passed=False,
            detail="; ".join(failures),
            checker="citation-grounding",
        )
    return AccuracyCheckResult(
        name="citation-grounding",
        passed=True,
        detail=f"{len(citations)} citation(s) grounded in original",
        checker="citation-grounding",
    )


# ======================================================================
# 4. Scope containment check
# ======================================================================


def check_scope_containment(
    patch: PatchLike,
    *,
    step: PlanStepLike,
) -> AccuracyCheckResult:
    """Verify the patch only touches files listed in ``step.files``."""
    touched = {patch.path} if patch.path else set()
    allowed = {f for f in step.files if f}
    if not allowed:
        return AccuracyCheckResult(
            name="scope-containment",
            passed=True,
            detail="step declares no files — scope unconstrained",
            checker="scope-containment",
        )
    unexpected = touched - allowed
    if unexpected:
        return AccuracyCheckResult(
            name="scope-containment",
            passed=False,
            detail=(
                f"patch touches {sorted(unexpected)!r}, not in step.files "
                f"{sorted(allowed)!r}"
            ),
            checker="scope-containment",
        )
    return AccuracyCheckResult(
        name="scope-containment",
        passed=True,
        detail=f"patch confined to {sorted(touched)!r}",
        checker="scope-containment",
    )


# ======================================================================
# 5. AST-level semantic diff
# ======================================================================


def _symbols(source: str) -> dict[str, list[int]]:
    """Map top-level symbol name -> [line numbers] defined in *source*."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    symbols: dict[str, list[int]] = {}
    for node in tree.body:
        name = _node_name(node)
        if name:
            symbols.setdefault(name, []).append(node.lineno)
    return symbols


def _node_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                return target.id
    return None


def check_ast_semantic(
    *,
    original: str,
    modified: str,
    path: str,
) -> AccuracyCheckResult:
    """Compare top-level symbols in original vs modified.

    Flags symbols removed or added (unexpected structural change) and
    reports symbols whose defining lines shifted.
    """
    before = _symbols(original)
    after = _symbols(modified)

    removed = set(before) - set(after)
    added = set(after) - set(before)
    problems: List[str] = []
    if removed:
        problems.append(f"removed: {sorted(removed)!r}")
    if added:
        problems.append(f"added: {sorted(added)!r}")

    if problems:
        return AccuracyCheckResult(
            name="ast-semantic",
            passed=False,
            detail="; ".join(problems),
            checker="ast-semantic",
        )
    detail = f"{len(after)} top-level symbol(s) preserved"
    return AccuracyCheckResult(
        name="ast-semantic",
        passed=True,
        detail=detail,
        checker="ast-semantic",
    )


# ======================================================================
# 6. Multi-sample consistency
# ======================================================================


def check_consistency(
    *,
    apply_fn: Callable[[str], Optional[str]],
    workdir: str,
    samples: int = 3,
) -> AccuracyCheckResult:
    """Run *apply_fn* *samples* times in isolated copies of *workdir*.

    Each sample gets a fresh copy; the produced diffs must all match.
    Returns failure if any sample differs or fails to apply.
    """
    if samples < 2:
        return AccuracyCheckResult(
            name="consistency",
            passed=True,
            detail="samples < 2 — consistency check skipped",
            checker="consistency",
        )

    diffs: List[Optional[str]] = []
    for _ in range(samples):
        with tempfile.TemporaryDirectory() as tmp:
            _copy_tree(workdir, tmp)
            diffs.append(apply_fn(tmp))

    if any(d is None for d in diffs):
        return AccuracyCheckResult(
            name="consistency",
            passed=False,
            detail="one or more samples failed to apply a patch",
            checker="consistency",
        )
    first = diffs[0]
    if any(d != first for d in diffs[1:]):
        return AccuracyCheckResult(
            name="consistency",
            passed=False,
            detail=f"samples produced {len(set(diffs))} distinct diff(s)",
            checker="consistency",
        )
    return AccuracyCheckResult(
        name="consistency",
        passed=True,
        detail=f"{samples} sample(s) converged on identical diff",
        checker="consistency",
    )


def _copy_tree(src: str, dst: str) -> None:
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.mkdir(parents=True, exist_ok=True)
    for entry in src_path.iterdir():
        target = dst_path / entry.name
        if entry.is_dir():
            _copy_tree(str(entry), str(target))
        else:
            target.write_bytes(entry.read_bytes())


# ======================================================================
# 7. Symbol resolution check
# ======================================================================


def check_symbol_resolution(
    *,
    modified: str,
    path: str,
) -> AccuracyCheckResult:
    """Check that names referenced in ``modified`` are defined or imported.

    Walks AST Name nodes (Load context) and verifies each resolves to a
    top-level definition in the file or an imported name. Undefined
    names are reported as potential hallucinated references.
    """
    try:
        tree = ast.parse(modified)
    except SyntaxError:
        return AccuracyCheckResult(
            name="symbol-resolution",
            passed=False,
            detail="modified file has syntax errors",
            checker="symbol-resolution",
        )

    defined: set[str] = set()
    imported: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module.split(".")[0])
            for alias in node.names:
                imported.add(alias.asname or alias.name)

    undefined: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            name = node.id
            if name in defined or name in imported or name in _BUILTINS:
                continue
            undefined.append(name)

    if undefined:
        return AccuracyCheckResult(
            name="symbol-resolution",
            passed=False,
            detail=(
                f"possibly undefined names: {sorted(set(undefined))!r}"
            ),
            checker="symbol-resolution",
        )
    return AccuracyCheckResult(
        name="symbol-resolution",
        passed=True,
        detail="all referenced names resolve",
        checker="symbol-resolution",
    )


_BUILTINS = {
    "abs", "all", "any", "ascii", "bin", "bool", "breakpoint", "bytearray",
    "bytes", "callable", "chr", "classmethod", "compile", "complex", "delattr",
    "dict", "dir", "divmod", "enumerate", "eval", "exec", "filter", "float",
    "format", "frozenset", "getattr", "globals", "hasattr", "hash", "help",
    "hex", "id", "input", "int", "isinstance", "issubclass", "iter", "len",
    "list", "locals", "map", "max", "memoryview", "min", "next", "object",
    "oct", "open", "ord", "pow", "print", "property", "range", "repr",
    "reversed", "round", "set", "setattr", "slice", "sorted", "staticmethod",
    "str", "sum", "super", "tuple", "type", "vars", "zip", "__import__",
    "True", "False", "None",
}


# ======================================================================
# 9. Lint / typecheck
# ======================================================================


def check_lint_typecheck(
    *,
    path: str,
    extra_commands: Optional[Sequence[Sequence[str]]] = None,
) -> AccuracyCheckResult:
    """Run syntax check plus optional external linters/typecheckers.

    *extra_commands* are run with cwd = parent of *path* (e.g.
    ``["ruff", "check", path]`` or ``["mypy", path]``). A command that is
    not installed is skipped (not a failure).
    """
    problems: List[str] = []

    guard = check_python_syntax(path)
    if guard is not None:
        problems.append(f"syntax: {guard}")

    for cmd in extra_commands or []:
        try:
            completed = subprocess.run(
                list(cmd),
                cwd=str(Path(path).parent),
                capture_output=True,
                text=True,
                timeout=60.0,
            )
            if completed.returncode != 0:
                problems.append(
                    f"{' '.join(cmd)}: "
                    f"{(completed.stdout + completed.stderr).strip()[:200]}"
                )
        except FileNotFoundError:
            # Tool not installed — skip rather than fail.
            continue
        except (OSError, subprocess.TimeoutExpired) as exc:
            problems.append(f"{' '.join(cmd)}: error {exc}")

    if problems:
        return AccuracyCheckResult(
            name="lint-typecheck",
            passed=False,
            detail="; ".join(problems),
            checker="lint-typecheck",
        )
    tools = ", ".join(" ".join(c) for c in (extra_commands or [])) or "syntax only"
    return AccuracyCheckResult(
        name="lint-typecheck",
        passed=True,
        detail=f"clean ({tools})",
        checker="lint-typecheck",
    )


# ======================================================================
# 8. Diff validation (already in diff_validator) — re-exported convenience
# ======================================================================


def check_diff_validation(
    patch: PatchLike,
    *,
    original: str,
    modified: str,
    path: Optional[str] = None,
) -> AccuracyCheckResult:
    """Re-run :func:`mcpeanut.validation.validate_patch` as an accuracy check."""
    result = validate_patch(
        patch, original=original, modified=modified, path=path
    )
    detail = result.message
    if not result.round_trip_ok:
        detail += "; claimed diff does not round-trip"
    return AccuracyCheckResult(
        name="diff-validation",
        passed=result.matched and result.round_trip_ok,
        detail=detail,
        checker="diff-validation",
    )


# ======================================================================
# Suite
# ======================================================================


@dataclass(slots=True)
class AccuracySuite:
    """Run all accuracy checkers for one patched step.

    Checkers that cannot run (missing data) pass vacuously rather than
    failing the step, so the suite degrades gracefully.
    """

    enable_success_criteria: bool = True
    enable_regression: bool = False
    enable_citation: bool = True
    enable_scope: bool = True
    enable_ast: bool = True
    enable_consistency: bool = False
    enable_symbols: bool = True
    enable_lint: bool = True
    enable_diff_validation: bool = True

    test_command: Optional[Sequence[str]] = None
    apply_fn: Optional[Callable[[str], Optional[str]]] = None
    consistency_samples: int = 3
    lint_commands: Optional[Sequence[Sequence[str]]] = None

    # Regression guard state: populated by the engine before/after the run.
    regression_before: Optional[tuple[bool, str]] = None
    regression_after: Optional[tuple[bool, str]] = None

    def check_step(
        self,
        *,
        step: PlanStepLike,
        patch: PatchLike,
        original: str,
        modified: str,
        path: Optional[str] = None,
    ) -> AccuracyReport:
        target_path = path or patch.path
        results: List[AccuracyCheckResult] = []

        if self.enable_diff_validation:
            results.append(
                check_diff_validation(
                    patch, original=original, modified=modified, path=target_path
                )
            )
        if self.enable_success_criteria:
            results.append(
                check_success_criteria(
                    step, original=original, modified=modified, path=target_path
                )
            )
        if self.enable_citation:
            results.append(
                check_citation_grounding(step, original=original, path=target_path)
            )
        if self.enable_scope:
            results.append(check_scope_containment(patch, step=step))
        if self.enable_ast:
            results.append(
                check_ast_semantic(
                    original=original, modified=modified, path=target_path
                )
            )
        if self.enable_symbols:
            results.append(
                check_symbol_resolution(modified=modified, path=target_path)
            )
        if self.enable_lint:
            results.append(
                check_lint_typecheck(
                    path=target_path, extra_commands=self.lint_commands
                )
            )
        if self.enable_consistency and self.apply_fn is not None:
            results.append(
                check_consistency(
                    apply_fn=self.apply_fn,
                    workdir=str(Path(target_path).parent)
                    if target_path
                    else ".",
                    samples=self.consistency_samples,
                )
            )
        if self.enable_regression and self.test_command is not None:
            before = self.regression_before or (False, "")
            after = self.regression_after or (False, "")
            results.append(
                check_regression(
                    test_command=self.test_command,
                    workdir=str(Path(target_path).parent)
                    if target_path
                    else ".",
                    before_passed=before[0],
                    after_passed=after[0],
                    before_output=before[1],
                    after_output=after[1],
                )
            )

        return AccuracyReport(step_id=step.step_id, results=tuple(results))
