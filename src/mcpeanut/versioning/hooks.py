"""Integration hooks between the version store and the coding engine.

Before any patch is applied, the affected files are snapshotted so the
user can roll back a hallucinated or destructive change.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional, Protocol

from mcpeanut.versioning import VersionStore


class StepLike(Protocol):
    """Structural stand-in for a coding plan step.

    Defined here (rather than imported from mcpeanut.coding) so
    versioning does not depend on coding — coding depends on
    versioning, and the reverse edge would be a cycle.
    """

    step_id: str
    description: str
    files: Sequence[str]


class TaskLike(Protocol):
    """Structural stand-in for a coding task state (see StepLike)."""

    _version_ids: list[dict[str, Any]]


class VersionedPatchHandler:
    """Wrapper around a PatchHandler that snapshots files before each step.

    Use this instead of a bare PatchHandler when you want every patch
    step to be non-destructive and rollback-able.
    """

    def __init__(
        self,
        handler,
        store: Optional[VersionStore] = None,
        project_root: str | None = None,
    ) -> None:
        self._handler = handler
        self.store = store or VersionStore()
        self.project_root = project_root or "."

    def apply(self, task_state: TaskLike, step: StepLike):
        """Snapshot the step's files, then delegate to the wrapped handler.

        The version id is stored on the returned PatchRecord's diff
        metadata is not available (PatchRecord is frozen), so we attach
        it to the task state via the version_ids list if present, or we
        simply log it.  Callers can retrieve versions via the store.
        """
        files = [f for f in step.files if f]
        if files:
            version_id = self.store.save_snapshot(
                file_paths=files,
                message=f"Before step {step.step_id}: {step.description}",
                project_root=self.project_root,
            )
            # Attach version info to the task state for later rollback.
            if not hasattr(task_state, "_version_ids"):
                task_state._version_ids = []  # type: ignore[attr-defined]
            task_state._version_ids.append(  # type: ignore[attr-defined]
                {
                    "step_id": step.step_id,
                    "version_id": version_id,
                    "files": files,
                }
            )

        return self._handler.apply(task_state, step)


def rollback_step(
    task_state: TaskLike,
    step_id: str,
    store: Optional[VersionStore] = None,
    project_root: str | None = None,
) -> str:
    """Restore all files touched by a step to their pre-step version.

    Returns the version id that was restored.
    """
    store = store or VersionStore()
    project_root = project_root or "."

    version_ids = getattr(task_state, "_version_ids", None) or []
    for entry in reversed(version_ids):
        if entry["step_id"] == step_id:
            store.restore_snapshot(
                version_id=entry["version_id"],
                file_paths=entry["files"],
                project_root=project_root,
            )
            return entry["version_id"]

    raise KeyError(f"No snapshot found for step {step_id!r}")


def rollback_all(
    task_state: TaskLike,
    store: Optional[VersionStore] = None,
    project_root: str | None = None,
) -> list[str]:
    """Restore every versioned step to its pre-step state, in reverse order.

    Returns the list of restored version ids.
    """
    store = store or VersionStore()
    project_root = project_root or "."

    version_ids = getattr(task_state, "_version_ids", None) or []
    restored: list[str] = []
    for entry in reversed(version_ids):
        store.restore_snapshot(
            version_id=entry["version_id"],
            file_paths=entry["files"],
            project_root=project_root,
        )
        restored.append(entry["version_id"])
    return restored
