"""Compare applied code changes with the LLM's claimed diff.

The central idea: run the LLM's suggested patch, then diff the original
file against the modified file and check that the resulting diff matches
what the model said it would do. A mismatch means the change that landed
is not the change that was described — a strong signal of a hallucinated
or misapplied patch.

Original file contents are recovered from the pre-step snapshots kept by
:class:`mcpeanut.versioning.VersionStore` (the coding engine snapshots
every step's files before applying a patch).
"""

from __future__ import annotations

import difflib
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from mcpeanut.coding.models import PatchRecord, TaskState

from mcpeanut.versioning import VersionStore

_HUNK_HEADER = re.compile(
    r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@"
)


def compute_unified_diff(
    original: str,
    modified: str,
    *,
    path: str = "",
    fromfile: str = "a",
    tofile: str = "b",
) -> str:
    """Return a unified diff of ``original`` versus ``modified`` for ``path``.

    Returns an empty string when the two contents are identical.
    """
    from_lines = original.splitlines(keepends=True)
    to_lines = modified.splitlines(keepends=True)
    from_label = f"{fromfile}/{path}" if path else fromfile
    to_label = f"{tofile}/{path}" if path else tofile
    diff = difflib.unified_diff(from_lines, to_lines, fromfile=from_label, tofile=to_label)
    return "".join(diff)


def normalize_diff(diff: str) -> str:
    """Normalize a diff so cosmetic differences do not cause false mismatches.

    Drops the ``---``/``+++`` file headers (which vary by producer), strips
    trailing whitespace from every line, and drops trailing blank lines.
    Line endings are normalized by ``splitlines``.
    """
    lines = [line.rstrip() for line in diff.splitlines()]
    lines = [
        line
        for line in lines
        if not line.startswith("--- ") and not line.startswith("+++ ")
    ]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def apply_unified_diff(diff: str, original: str) -> Optional[str]:
    """Apply a unified diff to *original*, returning the resulting text.

    Returns ``None`` when the diff cannot be applied cleanly (missing
    hunks, context mismatch, or truncated context).
    """
    orig_lines = original.splitlines(keepends=True)
    diff_lines = diff.splitlines(keepends=True)

    # ------------------------------------------------------------------
    # Parse hunks.
    # ------------------------------------------------------------------
    hunks: List[tuple[int, int, int, int, List[str]]] = []
    i = 0
    while i < len(diff_lines):
        line = diff_lines[i]
        match = _HUNK_HEADER.match(line)
        if not match:
            i += 1
            continue
        old_start = int(match.group(1))
        old_count = int(match.group(2) or 1)
        new_start = int(match.group(3))
        new_count = int(match.group(4) or 1)
        i += 1
        hunk_lines: List[str] = []
        while i < len(diff_lines) and not _HUNK_HEADER.match(diff_lines[i]):
            hunk_lines.append(diff_lines[i])
            i += 1
        hunks.append((old_start, old_count, new_start, new_count, hunk_lines))

    if not hunks:
        return None

    # ------------------------------------------------------------------
    # Apply hunks in order, walking the original line stream.
    # ------------------------------------------------------------------
    result: List[str] = []
    orig_index = 0

    for old_start, _old_count, _new_start, _new_count, hunk_lines in hunks:
        target = old_start - 1  # 1-based -> 0-based
        while orig_index < target:
            if orig_index >= len(orig_lines):
                return None
            result.append(orig_lines[orig_index])
            orig_index += 1

        for hl in hunk_lines:
            if hl.startswith("\\"):
                # "\ No newline at end of file" marker — not content.
                continue
            content = hl[1:] if hl[:1] in (" ", "-", "+") else None
            if content is None:
                # Unknown line inside a hunk — cannot apply safely.
                return None
            if hl.startswith(" "):
                if orig_index >= len(orig_lines):
                    return None
                if orig_lines[orig_index] != content:
                    return None  # context mismatch
                result.append(orig_lines[orig_index])
                orig_index += 1
            elif hl.startswith("-"):
                if orig_index >= len(orig_lines):
                    return None
                if orig_lines[orig_index] != content:
                    return None  # removed line doesn't match original
                orig_index += 1  # removed line: drop from output
            elif hl.startswith("+"):
                result.append(content)

    while orig_index < len(orig_lines):
        if orig_index >= len(orig_lines):
            break
        result.append(orig_lines[orig_index])
        orig_index += 1

    return "".join(result)


def _original_from_snapshot(
    store: VersionStore,
    version_id: str,
    file_path: str,
    *,
    project_root: str = ".",
) -> str:
    """Restore ``file_path`` from ``version_id`` into a temp dir and return its content."""
    with tempfile.TemporaryDirectory() as tmp:
        store.restore_snapshot(
            version_id=version_id,
            file_paths=[file_path],
            project_root=tmp,
        )
        restored = Path(tmp) / file_path
        if restored.exists() and restored.is_file():
            return restored.read_text(encoding="utf-8")
    return ""


def read_original_from_snapshot(
    store: VersionStore,
    version_id: str,
    file_path: str,
    *,
    project_root: str = ".",
) -> str:
    """Public wrapper around :func:`_original_from_snapshot`."""
    return _original_from_snapshot(store, version_id, file_path, project_root=project_root)


@dataclass(frozen=True, slots=True)
class DiffValidationResult:
    """Outcome of validating one applied patch against its claimed diff.

    Attributes:
        patch_id: id of the patch record being validated.
        step_id: the plan step the patch belongs to.
        path: file path the patch touches.
        matched: True when the actual diff equals the claimed diff.
        actual_diff: unified diff computed from original -> modified on disk.
        claimed_diff: the diff the LLM claimed to produce (from the patch record).
        round_trip_ok: True when applying the claimed diff to the original
            reproduces the modified file on disk.
        round_trip_result: the text produced by applying the claimed diff,
            or ``None`` when it could not be applied.
        message: human-readable pass/fail note.
        original: original file content recovered from the pre-step snapshot.
        modified: current file content on disk.
    """

    patch_id: str
    step_id: str
    path: str
    matched: bool
    actual_diff: str
    claimed_diff: str
    round_trip_ok: bool = False
    round_trip_result: Optional[str] = None
    message: str = ""
    original: str = ""
    modified: str = ""


def validate_patch(
    patch: PatchRecord,
    *,
    original: str,
    modified: str,
    path: Optional[str] = None,
) -> DiffValidationResult:
    """Compare the actual diff (``original`` -> ``modified``) with the claimed diff.

    ``matched`` is True only when the normalized actual diff equals the
    normalized claimed diff. ``round_trip_ok`` is True when applying the
    claimed diff to ``original`` reproduces ``modified``.
    """
    target_path = path or patch.path
    actual = compute_unified_diff(original, modified, path=target_path)
    matched = normalize_diff(actual) == normalize_diff(patch.diff or "")

    round_trip_result: Optional[str] = None
    round_trip_ok = False
    claimed = patch.diff or ""
    if claimed.strip():
        round_trip_result = apply_unified_diff(claimed, original)
        if round_trip_result is not None:
            round_trip_ok = round_trip_result == modified

    if matched and round_trip_ok:
        message = f"applied diff matches claimed diff for {target_path}"
    elif matched:
        message = (
            f"applied diff matches claimed diff for {target_path}, "
            f"but claimed diff does not round-trip cleanly"
        )
    else:
        message = f"applied diff differs from claimed diff for {target_path}"
    return DiffValidationResult(
        patch_id=patch.patch_id,
        step_id=patch.step_id,
        path=target_path,
        matched=matched,
        actual_diff=actual,
        claimed_diff=claimed,
        round_trip_ok=round_trip_ok,
        round_trip_result=round_trip_result,
        message=message,
        original=original,
        modified=modified,
    )


def validate_task(
    task_state: TaskState,
    *,
    store: VersionStore,
    workspace: str = ".",
) -> List[DiffValidationResult]:
    """Validate every patch in a task against the files on disk.

    The original content of each patched file is recovered from the
    pre-step snapshot recorded on the task state (``_version_ids``).
    Returns one :class:`DiffValidationResult` per patch, in patch order.
    """
    results: List[DiffValidationResult] = []
    version_by_step = {
        entry["step_id"]: entry for entry in getattr(task_state, "_version_ids", [])
    }
    for patch in task_state.patches:
        entry = version_by_step.get(patch.step_id)
        if entry is None:
            results.append(
                DiffValidationResult(
                    patch_id=patch.patch_id,
                    step_id=patch.step_id,
                    path=patch.path,
                    matched=False,
                    actual_diff="",
                    claimed_diff=patch.diff or "",
                    message=(
                        f"no pre-step snapshot for step {patch.step_id!r}; "
                        f"cannot validate {patch.path}"
                    ),
                )
            )
            continue
        original = read_original_from_snapshot(
            store, entry["version_id"], patch.path, project_root=workspace
        )
        target = Path(workspace) / patch.path
        modified = target.read_text(encoding="utf-8") if target.exists() else ""
        results.append(
            validate_patch(patch, original=original, modified=modified, path=patch.path)
        )
    return results


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Aggregate outcome of validating all patches in a task."""

    task_id: str
    results: tuple[DiffValidationResult, ...] = field(default_factory=tuple)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def matched_count(self) -> int:
        return sum(1 for r in self.results if r.matched)

    @property
    def failed_count(self) -> int:
        return self.total - self.matched_count

    @property
    def all_matched(self) -> bool:
        return all(r.matched for r in self.results)

    @property
    def failed_results(self) -> List[DiffValidationResult]:
        return [r for r in self.results if not r.matched]

    def summary(self) -> str:
        status = "all matched" if self.all_matched else "mismatches found"
        return (
            f"Task {self.task_id}: {self.matched_count}/{self.total} "
            f"patches matched claimed diffs ({status})."
        )


@dataclass(frozen=True, slots=True)
class DiffValidationCheck:
    """A check that validates a coding task's patches against claimed diffs.

    Executed by :class:`mcpeanut.verification.runner.ValidationRunner`
    instead of a subprocess. Mirrors the shape of
    :class:`mcpeanut.verification.models.VerificationCheck` so it can be
    dropped into the same ``List[VerificationCheck]`` sequence, but carries
    the ``task_id`` needed to look up the task's patches.
    """

    name: str
    task_id: str
    command: List[str] = field(default_factory=list)
    working_dir: str = "."
    timeout_seconds: float = 120.0
