"""Structural types validation needs from coding-task objects.

These protocols replace direct imports of ``mcpeanut.coding.models``
(PatchRecord / PlanStep / TaskState), which made ``validation``
depend on ``coding`` while ``coding`` depends on ``validation``.
Any object with these attributes satisfies the protocol — no
registration or inheritance required.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class PatchLike(Protocol):
    patch_id: str
    step_id: str
    path: str
    diff: str | None


class PlanStepLike(Protocol):
    step_id: str
    description: str
    files: Sequence[str]
    success_criteria: Sequence[str]


class TaskLike(Protocol):
    patches: Sequence[PatchLike]


__all__ = ["PatchLike", "PlanStepLike", "TaskLike"]
