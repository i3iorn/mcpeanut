"""Model-driven patch handler for the background daemon.

``McPeanutPatchHandler`` implements the :class:`PatchHandler` protocol
by running a real agent loop (model -> tool calls -> MCP execution ->
repeat) for each plan step, then computing the unified diff between the
pre-step snapshot and the file state the agent produced on disk.

The handler is wired into :class:`CodingEngine` in place of
``NullPatchHandler`` when the daemon has access to an LLM provider and
MCP tool server(s).  When either is unavailable, the daemon falls back
to ``NullPatchHandler`` (plan-only mode).
"""

from __future__ import annotations

import difflib
import time
from pathlib import Path
from typing import Optional

from mcpeanut.agent import Agent, AgentConfig
from mcpeanut.coding import PatchRecord, PatchError
from mcpeanut.coding.context import build_task_context
from mcpeanut.coding.models import PlanStep, TaskState
from peanut_logging import get_logger
from peanut_providers import ProviderClient, ModelSettings, create_provider
from peanut_core.runtime_context import runtime_context
from peanut_tools import ToolExecutor
from mcpeanut.validation.diff_validator import read_original_from_snapshot
from mcpeanut.versioning import VersionStore

_logger = get_logger("daemon.patch_handler")


class McPeanutPatchHandler:
    """Apply a plan step by running an LLM-driven agent loop.

    Responsibilities per :meth:`apply`:
      1. Build step-specific context (requirements, prior patches,
         findings, related symbols).
      2. Run the agent loop: the model proposes MCP tool calls, the
         :class:`ToolExecutor` executes them against MCP server(s),
         results are fed back to the model, until the model produces
         a final text answer.
      3. Compute a unified diff between the pre-step snapshot (taken by
         :class:`CodingEngine` before this step) and the file state on
         disk after the agent ran.
      4. Return a :class:`PatchRecord` carrying that claimed diff.
    """

    def __init__(
        self,
        provider: ProviderClient,
        executor: ToolExecutor,
        version_store: VersionStore,
        *,
        agent_config: Optional[AgentConfig] = None,
    ) -> None:
        self.provider = provider
        self.executor = executor
        self.version_store = version_store
        self.agent_config = agent_config or AgentConfig()

    # ------------------------------------------------------------------
    # PatchHandler protocol
    # ------------------------------------------------------------------

    def apply(self, task_state: TaskState, step: PlanStep) -> PatchRecord:
        """Execute one plan step through the agent loop.

        Returns a :class:`PatchRecord` whose ``diff`` is the unified diff
        between the pre-step snapshot and the file state on disk after
        the agent finished.  Raises :class:`PatchError` if the step has
        no files to modify or the agent cannot produce a result.
        """
        step_files = [f for f in (step.files or []) if f]
        if not step_files:
            raise PatchError(
                step.step_id,
                "step declares no files to modify",
            )

        context = build_task_context(task_state, step)
        step_prompt = (
            f"Implement step {step.step_id}: {step.description}\n"
            f"Files to modify: {', '.join(step_files)}\n"
            f"Success criteria: "
            f"{', '.join(step.success_criteria) if step.success_criteria else 'none'}\n"
            "Use the available MCP tools to read, edit, and write files "
            "as needed. When the step is complete, provide a short "
            "summary of what changed."
        )

        agent = Agent(
            provider=self.provider,
            executor=self.executor,
            config=self.agent_config,
        )

        # Fold step-specific context into the system prompt before the
        # first model call.  Agent.run() adds runtime_context + the user
        # prompt on top of whatever is already in the conversation.
        agent.conversation.add_context({"step_context": context})
        agent.conversation.add_context(runtime_context())

        agent.run(step_prompt)

        # ------------------------------------------------------------------
        # Compute the claimed diff per modified file: original (from the
        # pre-step snapshot taken by CodingEngine) -> modified (on disk).
        # ------------------------------------------------------------------
        version_id = self._current_version_id(task_state, step.step_id)
        records: list[PatchRecord] = []

        for path in step_files:
            original = self._original_content(version_id, path, task_state.workspace)
            target = Path(task_state.workspace) / path
            modified = (
                target.read_text(encoding="utf-8") if target.exists() else ""
            )
            diff = self._unified_diff(original, modified, path)

            records.append(
                PatchRecord(
                    patch_id=f"patch_{task_state.task_id}_{step.step_id}",
                    path=path,
                    diff=diff,
                    step_id=step.step_id,
                    applied_at=time.time(),
                )
            )

        # Return the first record (engine handles single-file steps);
        # multi-file steps produce one record per file but the engine
        # only consumes the first return value.  Subsequent records are
        # persisted by the caller if needed.
        return records[0]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _current_version_id(
        self, task_state: TaskState, step_id: str
    ) -> Optional[str]:
        """Return the version_id recorded for this step, if any."""
        for entry in reversed(getattr(task_state, "_version_ids", []) or []):
            if entry.get("step_id") == step_id:
                return entry.get("version_id")
        return None

    def _original_content(
        self,
        version_id: Optional[str],
        path: str,
        workspace: str,
    ) -> str:
        """Recover the pre-step file content from the version snapshot."""
        if not version_id:
            return ""
        try:
            return read_original_from_snapshot(
                self.version_store,
                version_id,
                path,
                project_root=workspace,
            )
        except Exception as exc:  # pragma: no cover - defensive
            _logger.debug(
                "could not read original from snapshot",
                extra={
                    "event": "snapshot_read_error",
                    "path": path,
                    "error": str(exc),
                },
            )
            return ""

    @staticmethod
    def _unified_diff(original: str, modified: str, path: str) -> str:
        """Produce a unified diff string from original -> modified."""
        if original == modified:
            return ""
        orig_lines = original.splitlines(keepends=True)
        mod_lines = modified.splitlines(keepends=True)
        diff = difflib.unified_diff(
            orig_lines,
            mod_lines,
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
        return "".join(diff)


def build_patch_handler(
    provider_name: str,
    model: str,
    executor: ToolExecutor,
    version_store: VersionStore,
    *,
    agent_config: Optional[AgentConfig] = None,
) -> McPeanutPatchHandler:
    """Factory: build a :class:`McPeanutPatchHandler` from config values.

    Raises :class:`peanut_providers.ProviderError` if the provider
    cannot be constructed.  Callers catch this and fall back to
    ``NullPatchHandler``.
    """
    provider = create_provider(
        provider_name,
        ModelSettings(model=model),
    )
    return McPeanutPatchHandler(
        provider=provider,
        executor=executor,
        version_store=version_store,
        agent_config=agent_config,
    )
