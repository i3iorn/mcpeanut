"""Shared core logic for running a coding task.

Both the foreground CLI (`mcpeanut coding`) and the background daemon's
`run_task` IPC handler call into this module so there is a single
implementation of task execution, not two divergent copies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from mcpeanut.coding import CodingEngine, NullPatchHandler, TaskStateStore
from peanut_repository import RepositoryIndexer
from mcpeanut.versioning import VersionStore


def execute_task(
    prompt: str,
    workspace: str,
    *,
    state_store: Optional[TaskStateStore] = None,
    version_store: Optional[VersionStore] = None,
    patch_handler=None,
    max_plan_steps: int = 10,
    indexer: Optional[RepositoryIndexer] = None,
    max_findings: int = 50,
) -> object:
    """Run a coding task end-to-end and return its final TaskState.

    Creates a CodingEngine, starts the task (extracting requirements and
    building a plan), runs it to completion, and returns the final
    TaskState.

    Callers own the lifecycle of any stores they pass in. Stores created
    here are closed before returning.
    """
    owns_store = state_store is None
    if state_store is None:
        db_path = str(Path(workspace) / "mcpeanut_coding.db")
        state_store = TaskStateStore(db_path)

    if version_store is None:
        version_store = VersionStore()

    try:
        engine = CodingEngine(
            state_store=state_store,
            patch_handler=patch_handler or NullPatchHandler(),
            store=version_store,
            max_plan_steps=max_plan_steps,
        )

        task = engine.start_task(request=prompt, workspace=workspace)
        final_state = engine.run(
            task.task_id,
            indexer=indexer,
            plan_builder=None,
            max_findings=max_findings,
        )
        return final_state
    finally:
        if owns_store:
            state_store.close()
