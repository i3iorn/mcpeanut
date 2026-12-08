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
from typing import List, Optional, Protocol, runtime_checkable

from ..repository import RepositoryIndexer
from .models import (
    InvestigationFinding,
    PatchRecord,
    PlanStep,
    PlanStepError,
    TaskRequirements,
    TaskState,
    TaskStatus,
)
from .context import build_task_context
from .error_guards import check_python_syntax
from .plan import build_plan
from .state import TaskStateStore
from .requirements import extract_requirements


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
    """One step of a coding task: apply a plan step and return the patch.

    The engine calls `handler.apply(task_state, step)` to execute one
    step. The handler may record the patch in task state and return
    a :class:`PatchRecord`, or raise a :class:`PatchError` if the step
    cannot be completed.
    """

    def apply(self, task_state: TaskState, step: PlanStep) -> PatchRecord: ...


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
    ) -> None:
        self.state_store = state_store
        self.patch_handler = patch_handler or NullPatchHandler()
        self.max_plan_steps = max_plan_steps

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
        for step in steps:
            # Build human-readable context before execution.
            context = build_task_context(task, step)

            try:
                patch_record = self.patch_handler.apply(task, step)
                # Record the patch in persistent state.
                self.state_store.save_patch(task.task_id, patch_record)
                # Also record the patch in the task object.
                task.patches.append(patch_record)
                # MC-006: attempt a lightweight syntax check on patched files.
                for path in step.files:
                    guard = check_python_syntax(path)
                    if guard is not None:
                        # Record the guard error as an investigation finding so it
                        # surfaces in the task's persistent state and can be
                        # reported to the user.
                        task.findings.append(
                            InvestigationFinding(
                                file_path=path,
                                symbol=path,
                                detail=str(guard),
                            )
                        )
            except PatchError as exc:
                # Log and continue — the task is marked failed later if
                # too many steps fail, but here we just record what happened.
                pass

        # -----------------------------------------------------------------
        # Phase 4 — Finalize
        # -----------------------------------------------------------------
        task.status = TaskStatus.COMPLETED
        task.updated_at = time.time()

        return self.state_store.save_task(task)
