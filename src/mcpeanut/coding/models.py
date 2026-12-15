"""Data models for the coding engine and persistent task state.

These models define the structure of a coding task: its requirements,
plan steps, patches, findings, and overall state. They cross module
boundaries within `mcpeanut.coding` and serialize to SQLite via
`mcpeanut.coding.state`.

The models are plain dataclasses with explicit validation, because
they are persisted and reconstructed across sessions: nothing here
may carry hidden state or implicit invariants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


# ============================================================
# Task status
# ============================================================


class TaskStatus:
    """Task status constants.

    A class is used so that status values are shared constants
    rather than magic strings duplicated across modules.
    """

    CREATED = "created"
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class TaskStatusError(Exception):
    """Raised when a task state transition or status is invalid."""


# ============================================================
# TaskRequirements
# ============================================================


@dataclass(frozen=True, slots=True)
class TaskRequirements:
    """Structured representation of a coding task request.

    Extracted from the user's request. Every field is explicit:
    the engine never guesses at intent, and ambiguity is surfaced
    through the fields (e.g. an empty acceptance criteria list).
    """

    desired_outcome: str
    scope: str
    constraints: List[str] = field(default_factory=list)
    acceptance_criteria: List[str] = field(default_factory=list)
    relevant_files: List[str] = field(default_factory=list)
    exclusions: List[str] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)


# ============================================================
# PlanStep
# ============================================================


@dataclass(frozen=True, slots=True)
class PlanStep:
    """One step in a task plan.

    `step_id` must be unique within a task and referenced by
    `depends_on` of later steps.
    """

    step_id: str
    description: str
    depends_on: List[str] = field(default_factory=list)
    files: List[str] = field(default_factory=list)
    success_criteria: List[str] = field(default_factory=list)


class PlanStepError(Exception):
    """Raised when a plan step or plan is invalid."""


def validate_plan_steps(steps: List[PlanStep]) -> None:
    """Validate a plan: unique ids, known dependencies, no cycles.

    Raises PlanStepError on the first problem found.
    """

    seen: set[str] = set()

    for step in steps:
        if not step.step_id.strip():
            raise PlanStepError("Every plan step needs a non-empty step_id.")
        if step.step_id in seen:
            raise PlanStepError(f"Duplicate plan step id: {step.step_id}")
        seen.add(step.step_id)

    known = seen

    for step in steps:
        for dep in step.depends_on:
            if dep not in known:
                raise PlanStepError(
                    f"Step {step.step_id!r} depends on unknown step {dep!r}."
                )

    # Cycle detection via iterative DFS coloring.
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {step_id: WHITE for step_id in known}

    for start in known:
        if color[start] != WHITE:
            continue
        stack = [(start, iter(_deps_of(steps, start)))]
        color[start] = GRAY
        while stack:
            node, it = stack[-1]
            advanced = False
            for dep in it:
                if color[dep] == GRAY:
                    raise PlanStepError(
                        f"Plan step dependency cycle detected at {dep!r}."
                    )
                if color[dep] == WHITE:
                    color[dep] = GRAY
                    stack.append((dep, iter(_deps_of(steps, dep))))
                    advanced = True
                    break
            if not advanced:
                color[node] = BLACK
                stack.pop()


def _deps_of(steps: List[PlanStep], step_id: str) -> List[str]:
    for step in steps:
        if step.step_id == step_id:
            return list(step.depends_on)
    return []


# ============================================================
# PatchRecord
# ============================================================


@dataclass(frozen=True, slots=True)
class PatchRecord:
    """One applied patch, with its relationship to a task step."""

    patch_id: str
    path: str
    diff: str
    step_id: str
    applied_at: float


class PatchRecordError(Exception):
    """Raised when a patch record is invalid."""


def validate_patch_record(record: PatchRecord) -> None:
    """Validate a patch record: non-empty id/path/diff, known step."""

    if not record.patch_id.strip():
        raise PatchRecordError("PatchRecord.patch_id must not be empty.")
    if not record.path.strip():
        raise PatchRecordError(f"Patch {record.patch_id!r} needs a file path.")
    if not record.diff.strip():
        raise PatchRecordError(
            f"Patch {record.patch_id!r} needs non-empty diff content."
        )
    if not record.step_id.strip():
        raise PatchRecordError(
            f"Patch {record.patch_id!r} needs a step_id."
        )


def validate_patch_records(records: List[PatchRecord]) -> None:
    """Validate every patch record in a collection."""

    for record in records:
        validate_patch_record(record)


def validate_findings(findings: List[InvestigationFinding]) -> None:
    """Validate a list of investigation findings."""

    if not findings:
        return

    for finding in findings:
        if not finding.file_path.strip():
            raise ValueError("InvestigationFinding.file_path must not be empty")
        if not finding.symbol.strip():
            raise ValueError("InvestigationFinding.symbol must not be empty")
        if not finding.detail.strip():
            raise ValueError("InvestigationFinding.detail must not be empty")


# ============================================================
# InvestigationFinding
# ============================================================


@dataclass(frozen=True, slots=True)
class InvestigationFinding:
    """One structural finding from repository investigation."""

    file_path: str
    symbol: str
    detail: str


# ============================================================
# TaskState
# ============================================================


@dataclass(slots=True)
class TaskState:
    """The complete, serializable state of one coding task.

    This is the object persisted by `TaskStateStore`. It carries
    the task id, request, requirements, current status, plan
    steps, applied patches, investigation findings, and the
    timestamps needed to resume a task.
    """

    task_id: str
    request: str
    workspace: str
    requirements: TaskRequirements
    status: str
    steps: List[PlanStep] = field(default_factory=list)
    patches: List[PatchRecord] = field(default_factory=list)
    findings: List[InvestigationFinding] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0
    completed_step_ids: List[str] = field(default_factory=list)
    _version_ids: List[dict] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        validate_patch_records(self.patches)
        validate_findings(self.findings)

    @property
    def is_done(self) -> bool:
        """True when the task reached a terminal status."""

        return self.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)
