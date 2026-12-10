"""Dedicated coding engine and persistent task state for mcpeanut.

This module provides the coding engine capability: a dedicated engine that
coordinates coding tasks (requirements extraction, repository investigation,
planning, implementation via patches, and persistent task state).

Usage::

    from mcpeanut.coding import CodingEngine, TaskRequirements, TaskState

    engine = CodingEngine()
    state = engine.start_task(
        request="Fix the parsing bug in src/utils.py",
        workspace="/path/to/repo",
    )

The engine stores task state persistently in SQLite so work can be resumed
across sessions, model failures, or restarts.

See Also:
    mcpeanut.coding.models - data models
    mcpeanut.coding.requirements - requirements extraction
    mcpeanut.coding.state - task state persistence
    mcpeanut.coding.engine - orchestration engine
"""

from .models import (
    TaskRequirements,
    PlanStep,
    PatchRecord,
    TaskStatus,
    TaskState,
    TaskStatusError,
    PlanStepError,
    PatchRecordError,
    InvestigationFinding,
)
from .error_guards import (
    GuardError,
    SyntaxErrorGuard,
    IndentationErrorGuard,
    ImportErrorGuard,
    NameErrorGuard,
    TypeErrorGuard,
    LinkerErrorGuard,
    parse_output,
    guard_from_exception,
    check_python_syntax,
)

from .requirements import extract_requirements

from .state import TaskStateStore

from .engine import CodingEngine, PatchHandler, NullPatchHandler, PatchError

from .plan import build_plan

from .context import build_task_context

from .investigation import investigate, build_search_terms

from .service import execute_task

__all__ = [
    "TaskRequirements",
    "PlanStep",
    "PatchRecord",
    "TaskStatus",
    "TaskState",
    "TaskStatusError",
    "PlanStepError",
    "PatchRecordError",
    "InvestigationFinding",
    "GuardError",
    "SyntaxErrorGuard",
    "IndentationErrorGuard",
    "ImportErrorGuard",
    "NameErrorGuard",
    "TypeErrorGuard",
    "LinkerErrorGuard",
    "parse_output",
    "guard_from_exception",
    "check_python_syntax",
    "extract_requirements",
    "TaskStateStore",
    "CodingEngine",
    "PatchHandler",
    "NullPatchHandler",
    "PatchError",
    "build_plan",
    "build_task_context",
    "investigate",
    "build_search_terms",
    "execute_task",
]
