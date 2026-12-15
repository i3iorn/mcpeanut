"""Coding engine orchestration.

The CodingEngine coordinates a coding task through its full workflow:

    1. Requirements extraction (extract_requirements)
    2. Task state creation and persistence (TaskStateStore)
    3. Repository investigation (RepositoryIndexer.search)
    4. Plan construction (build_plan, supplied or default)
    5. Step execution via patch application (PatchHandler protocol)
    6. Context building for each step (build_task_context)

It is intentionally lightweight: the default plan builder is deterministic
(no model call needed), and patch application is driven by an injected
PatchHandler so that different implementations (model-driven, tool-driven,
or plan-only) can be swapped without touching the engine core.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import List, Optional, Protocol, TYPE_CHECKING, runtime_checkable

from peanut_repository import RepositoryIndexer
from ..versioning import VersionStore
from .models import (
    InvestigationFinding,
    PatchRecord,
    PlanStep,
    PlanStepError,
    TaskRequirements,
    TaskState,
    TaskStatus,
)
from .error_guards import check_python_syntax
from .plan import build_plan
from .requirements import extract_requirements
from .state import TaskStateStore
from mcpeanut.validation import read_original_from_snapshot, validate_patch

if TYPE_CHECKING:
    from mcpeanut.validation import AccuracySuite, DiffValidationResult


_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "up", "about", "into", "over",
    "after", "is", "are", "was", "were", "be", "been", "being", "do",
    "does", "did", "will", "would", "should", "could", "can", "may",
    "might", "must", "shall", "not", "no", "this", "that", "these",
    "those", "it", "its", "as", "if", "then", "than", "so", "such",
    "fix", "add", "remove", "update", "change", "modify", "make",
    "please", "want", "need", "create", "implement",
})


def _build_search_terms(requirements: TaskRequirements) -> List[str]:
    """Derive search terms from the task's requirements."""

    terms: List[str] = []

    for path in requirements.relevant_files:
        if path not in terms:
            terms.append(path)

    text = requirements.desired_outcome
    for raw in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text):
        lowered = raw.lower()
        if lowered in _STOPWORDS:
            continue
        if lowered not in terms:
            terms.append(lowered)

    return terms


@runtime_checkable
class PatchHandler(Protocol):
    """One step of a coding task: apply a plan step and return its patch.

    The engine calls `handler.apply(task_state, step)` to execute one
    step. The handler may record the patch in task state and return
    a :class:`PatchRecord` (or a list of them for a multi-file step),
    or raise a :class:`PatchError` if the step cannot be completed. The
    returned diff is the handler's *claim* about what changed; the
    engine validates it independently against the pre-step snapshot.
    """

    def apply(
        self, task_state: TaskState, step: PlanStep
    ) -> PatchRecord | list[PatchRecord]: ...


class PatchError(Exception):
    """Raised by a PatchHandler when a step cannot be applied.

    This is a base exception; specific handlers may raise subclasses
    with more specific error information.
    """

    def __init__(self, step_id: str, reason: str, *args) -> None:
        super().__init__(f"Step {step_id!r}: {reason}", *args)
        self.step_id = step_id
        self.reason = reason


class NullPatchHandler:
    """Default handler that records intent without modifying source files.

    Every step receives a PatchRecord whose ``diff`` is the step's
    description — the handler never touches the filesystem. This keeps
    the engine running for planning-only workflows.
    """

    def apply(self, task_state: TaskState, step: PlanStep) -> PatchRecord:
        return PatchRecord(
            patch_id=f"patch_{task_state.task_id}_{step.step_id}",
            path=step.files[0] if step.files else "",
            diff=step.description,
            step_id=step.step_id,
            applied_at=0.0,
        )


class CodingEngine:
    """Dedicated coding engine for mcpeanut.

    Usage::

        from mcpeanut.coding import CodingEngine, TaskStateStore, NullPatchHandler

        store = TaskStateStore("mcpeanut_coding.db")
        engine = CodingEngine(store=store)

        task = engine.start_task(
            request="Fix the parsing bug in src/utils.py",
            workspace="/path/to/repo",
        )
        result = engine.run(task.task_id)
    """

    def __init__(
        self,
        *,
        state_store: TaskStateStore,
        patch_handler: Optional[PatchHandler] = None,
        max_plan_steps: int = 10,
        store: Optional[VersionStore] = None,
        max_repair_attempts: int = 3,
        accuracy_suite: Optional[AccuracySuite] = None,
    ) -> None:
        self.state_store = state_store
        self.patch_handler = patch_handler or NullPatchHandler()
        self.store = store or VersionStore()
        self.max_plan_steps = max_plan_steps
        self.max_repair_attempts = max_repair_attempts
        if accuracy_suite is not None:
            self.accuracy_suite = accuracy_suite
        else:
            from mcpeanut.validation import AccuracySuite

            self.accuracy_suite = AccuracySuite(
                enable_regression=False,
                enable_consistency=False,
            )

    # =====================================================
    # Public API
    # =====================================================

    def start_task(self, request: str, workspace: str) -> TaskState:
        """Create a new coding task from a user request.

        Returns the persisted ``TaskState`` object with status ``pending``.
        """
        requirements = extract_requirements(request)
        now = time.time()
        task = TaskState(
            task_id=f"task_{int(now * 1000) % 10**9}",
            request=request,
            workspace=workspace,
            requirements=requirements,
            status=TaskStatus.PENDING,
            created_at=now,
            updated_at=now,
        )
        self.state_store.create_task(task)
        return task

    @staticmethod
    def _as_records(raw) -> list[PatchRecord]:
        if raw is None:
            return []
        if isinstance(raw, (list, tuple)):
            return [record for record in raw if record is not None]
        return [raw]

    def _validate_records(
        self,
        task: TaskState,
        records: list[PatchRecord],
        version_id: Optional[str],
        step_files: list[str],
    ) -> list[tuple[PatchRecord, Optional[DiffValidationResult]]]:
        validated: list[tuple[PatchRecord, Optional[DiffValidationResult]]] = []
        for record in records:
            path = record.path or (step_files[0] if step_files else "")
            target = Path(task.workspace) / path
            modified = target.read_text(encoding="utf-8") if target.exists() else ""
            original = ""
            if version_id is not None:
                try:
                    original = read_original_from_snapshot(
                        self.store, version_id, path, project_root=task.workspace
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    task.findings.append(
                        InvestigationFinding(
                            file_path=path,
                            symbol=record.step_id,
                            detail=f"could not recover original from snapshot: {exc}",
                        )
                    )
            validated.append(
                (
                    record,
                    validate_patch(
                        record, original=original, modified=modified, path=path
                    ),
                )
            )
        return validated

    def _apply_step_with_repair(
        self,
        task: TaskState,
        step: PlanStep,
        version_id: Optional[str],
    ) -> list[tuple[PatchRecord, Optional[DiffValidationResult]]]:
        """Apply one step's patch(es), validating and repairing on mismatch.

        The step's files were already snapshotted (via ``version_id``) before
        this method is called. On a mismatch every affected file is rolled
        back to the pre-step snapshot and the handler is re-invoked, up to
        ``max_repair_attempts`` times. A deterministic handler that keeps
        producing the same (mismatched) diff is not retried endlessly.

        Returns every produced ``(patch_record, validation_result)`` pair;
        a multi-file handler may return several records for one step.
        """

        step_files = [f for f in step.files if f]
        path = step_files[0] if step_files else ""

        def _apply(raw_task: TaskState) -> list[PatchRecord]:
            return self._as_records(self.patch_handler.apply(raw_task, step))

        if not step_files:
            try:
                records = _apply(task)
            except PatchError:
                return []
            except Exception as exc:  # pragma: no cover - defensive
                task.findings.append(
                    InvestigationFinding(
                        file_path="",
                        symbol=step.step_id,
                        detail=f"handler raised {type(exc).__name__}: {exc}",
                    )
                )
                return []
            return [(record, None) for record in records]

        if version_id is None:
            try:
                records = _apply(task)
            except PatchError:
                return []
            except Exception as exc:  # pragma: no cover - defensive
                task.findings.append(
                    InvestigationFinding(
                        file_path=path,
                        symbol=step.step_id,
                        detail=f"handler raised {type(exc).__name__}: {exc}",
                    )
                )
                return []
            return self._validate_records(task, records, None, step_files)

        last_claims: Optional[tuple[str, ...]] = None
        validated: list[tuple[PatchRecord, Optional[DiffValidationResult]]] = []

        for attempt in range(self.max_repair_attempts):
            try:
                records = _apply(task)
            except PatchError:
                return []
            except Exception as exc:  # pragma: no cover - defensive
                task.findings.append(
                    InvestigationFinding(
                        file_path=path,
                        symbol=step.step_id,
                        detail=f"handler raised {type(exc).__name__}: {exc}",
                    )
                )
                return []

            validated = self._validate_records(
                task, records, version_id, step_files
            )

            if validated and all(
                result is None or (result.matched and result.round_trip_ok)
                for _record, result in validated
            ):
                return validated

            # Final attempt: report the mismatch after rolling back so
            # a failed validation leaves the workspace untouched.
            if attempt == self.max_repair_attempts - 1:
                break

            # Deterministic handler: retrying won't change the outcome.
            claims = tuple(record.diff for record, _result in validated)
            if claims == last_claims:
                break
            last_claims = claims

            # Roll back to the pre-step snapshot and let the handler retry.
            try:
                self.store.restore_snapshot(
                    version_id, step_files, project_root=task.workspace
                )
            except Exception as exc:  # pragma: no cover - defensive
                task.findings.append(
                    InvestigationFinding(
                        file_path=path,
                        symbol=step.step_id,
                        detail=f"rollback failed: {exc}",
                    )
                )
                break

        # Exhausted the repair budget without a matching validation:
        # fail closed by restoring every file to the pre-step snapshot.
        if validated and not all(
            result is None or (result.matched and result.round_trip_ok)
            for _record, result in validated
        ):
            try:
                self.store.restore_snapshot(
                    version_id, step_files, project_root=task.workspace
                )
            except Exception as exc:  # pragma: no cover - defensive
                task.findings.append(
                    InvestigationFinding(
                        file_path=path,
                        symbol=step.step_id,
                        detail=f"final rollback failed: {exc}",
                    )
                )

        return validated

    def run(
        self,
        task_id: str,
        *,
        indexer: Optional[RepositoryIndexer] = None,
        plan_builder=None,
        max_findings: int = 50,
    ) -> TaskState:
        """Execute the full workflow for a task.

        Steps performed:
          - Load task state
          - Investigate repository (lexical search over relevant files)
          - Build plan steps from requirements (default builder)
          - Execute each step via the PatchHandler
          - Persist patches and findings
          - Return final state

        All parameters are optional; the engine uses its configured
        defaults when ``None`` is passed.
        """
        task = self.state_store.load_task(task_id)
        if task is None:
            raise KeyError(f"Task {task_id!r} not found.")
        if task.status == TaskStatus.COMPLETED:
            return task

        # -----------------------------------------------------------------
        # Phase 1 — Repository investigation
        # -----------------------------------------------------------------
        findings: List[InvestigationFinding] = []

        if indexer is not None:
            try:
                search_terms = _build_search_terms(task.requirements)
                seen_keys = set()

                for term in search_terms:
                    if len(findings) >= max_findings:
                        break
                    results = indexer.search(term, limit=3)
                    for result in results:
                        symbol = result.path.rsplit("/", 1)[-1]
                        key = (result.path, symbol)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        findings.append(
                            InvestigationFinding(
                                file_path=result.path,
                                symbol=symbol,
                                detail=result.snippet,
                            )
                        )
            except Exception:  # pragma: no cover
                pass

        task.findings.extend(findings)

        # -----------------------------------------------------------------
        # Phase 2 — Planning
        # -----------------------------------------------------------------
        plan_builder = plan_builder or build_plan
        try:
            steps = plan_builder(
                task.requirements,
                max_steps=self.max_plan_steps,
            )
        except PlanStepError:
            task.status = TaskStatus.FAILED
            task.updated_at = time.time()
            return self.state_store.save_task(task)

        task.steps = steps
        task.status = TaskStatus.IN_PROGRESS

        # -----------------------------------------------------------------
        # Phase 3 — Step execution via PatchHandler
        # -----------------------------------------------------------------
        # Per-step checkpoints make the task resumable: a completed step
        # id is persisted as soon as its patches validate, and a later
        # run (e.g. after a daemon crash) skips it instead of re-applying
        # its patch to an already-modified file.
        all_validated = True
        completed_ids = set(getattr(task, "completed_step_ids", []) or [])
        for step in steps:
            if step.step_id in completed_ids:
                continue

            step_ok = True

            # Non-destructive: snapshot the step's files before any patch
            # is applied, so a hallucinated or destructive change can be
            # rolled back.  Skipped when there are no files to version.
            step_files = [f for f in step.files if f]
            version_id: Optional[str] = None
            if step_files:
                try:
                    version_id = self.store.save_snapshot(
                        file_paths=step_files,
                        message=f"Before step {step.step_id}: {step.description}",
                        project_root=task.workspace,
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    task.findings.append(
                        InvestigationFinding(
                            file_path=step_files[0],
                            symbol=step.step_id,
                            detail=f"pre-step snapshot failed: {exc}",
                        )
                    )
                    version_id = None
                    step_ok = False
                    all_validated = False
                if version_id is not None:
                    task._version_ids.append(
                        {
                            "step_id": step.step_id,
                            "version_id": version_id,
                            "files": step_files,
                        }
                    )

            try:
                validated_records = self._apply_step_with_repair(
                    task, step, version_id
                )
            except PatchError as exc:
                task.findings.append(
                    InvestigationFinding(
                        file_path=step_files[0] if step_files else "",
                        symbol=step.step_id,
                        detail=f"step failed: {exc}",
                    )
                )
                step_ok = False
                all_validated = False
                self.state_store.save_task(task)
                continue
            except Exception as exc:  # pragma: no cover - defensive
                task.findings.append(
                    InvestigationFinding(
                        file_path=step_files[0] if step_files else "",
                        symbol=step.step_id,
                        detail=f"step failed: {type(exc).__name__}: {exc}",
                    )
                )
                step_ok = False
                all_validated = False
                self.state_store.save_task(task)
                continue

            if not validated_records:
                step_ok = False
                all_validated = False

            for patch_record, result in validated_records:
                # Record the patch in persistent state.
                self.state_store.save_patch(task.task_id, patch_record)
                # Also record the patch in the task object.
                task.patches.append(patch_record)
                # Persist the validation result for after-the-fact review.
                if result is not None:
                    self.state_store.save_validation(task.task_id, result)
                    if not (result.matched and result.round_trip_ok):
                        step_ok = False
                        all_validated = False
                    # Accuracy suite: success criteria, citation grounding,
                    # scope containment, AST semantic diff, symbol resolution,
                    # lint/typecheck, and optional regression/consistency.
                    accuracy_report = self.accuracy_suite.check_step(
                        step=step,
                        patch=patch_record,
                        original=result.original,
                        modified=result.modified,
                        path=patch_record.path,
                    )
                    if not accuracy_report.passed:
                        step_ok = False
                        all_validated = False
                        for failure in accuracy_report.failures:
                            task.findings.append(
                                InvestigationFinding(
                                    file_path=patch_record.path,
                                    symbol=step.step_id,
                                    detail=(
                                        f"accuracy check {failure.name}: "
                                        f"{failure.detail}"
                                    ),
                                )
                            )
            # MC-006: lightweight syntax check on patched files, resolved
            # against the task workspace (not the process cwd).
            for path in step_files:
                absolute = Path(path)
                if not absolute.is_absolute():
                    absolute = Path(task.workspace) / path
                guard = check_python_syntax(str(absolute))
                if guard is not None:
                    task.findings.append(
                        InvestigationFinding(
                            file_path=path,
                            symbol=path,
                            detail=str(guard),
                        )
                    )
                    step_ok = False
                    all_validated = False

            if step_ok and step.step_id not in completed_ids:
                task.completed_step_ids.append(step.step_id)
                completed_ids.add(step.step_id)

            # Checkpoint after every step so a restart can resume here.
            task.updated_at = time.time()
            self.state_store.save_task(task)

        # -----------------------------------------------------------------
        # Phase 4 — Finalize
        # -----------------------------------------------------------------
        task.status = TaskStatus.COMPLETED if all_validated else TaskStatus.FAILED
        task.updated_at = time.time()

        return self.state_store.save_task(task)
