"""Model-driven patch handler for the background daemon.

``McPeanutPatchHandler`` implements the :class:`PatchHandler` protocol
by running a real agent loop (model -> tool calls -> MCP execution ->
repeat) for each plan step, then returning the unified diff(s) the
model *claims* it produced.  The model is required to end its turn
with a JSON object describing the patches; the engine independently
validates that claim against the pre-step snapshot and the files on
disk.  (Deriving the claim from the post-run disk state made the diff
validation tautological — it always matched itself.)

The handler is wired into :class:`CodingEngine` in place of
``NullPatchHandler`` when the daemon has access to an LLM provider and
MCP tool server(s).  When either is unavailable, the daemon falls back
to ``NullPatchHandler`` (plan-only mode).
"""

from __future__ import annotations

import time
import uuid
from typing import Optional

from mcpeanut.agent import Agent, AgentConfig
from mcpeanut.coding import PatchRecord, PatchError
from mcpeanut.coding.context import build_task_context
from mcpeanut.coding.models import PlanStep, TaskState
from mcpeanut.orchestration.json_parsing import (
    JSONExtractionError,
    extract_json_value,
)
from peanut_logging import get_logger
from peanut_providers import ProviderClient, ModelSettings, create_provider
from peanut_core.runtime_context import runtime_context
from peanut_tools import ToolExecutor
from mcpeanut.versioning import VersionStore

_logger = get_logger("daemon.patch_handler")

_CLAIM_INSTRUCTIONS = (
    "When the step is complete, reply with ONLY a JSON object of this "
    "exact shape, no prose and no markdown code fences:\n"
    '{"patches": [{"path": "<relative file path>", '
    '"diff": "<unified diff from the pre-step content to the final content>"}]}\n'
    "Example: {\"patches\": [{\"path\": \"app.py\", \"diff\": "
    "\"--- a/app.py\\n+++ b/app.py\\n@@ -1 +1 @@\\n-x = 1\\n+x = 2\"}]}\n"
    "Each diff must be a standard unified diff with ---/+++ and @@ "
    "headers. List every file from 'Files to modify' that you changed."
)


class McPeanutPatchHandler:
    """Apply a plan step by running an LLM-driven agent loop.

    Responsibilities per :meth:`apply`:
      1. Build step-specific context (requirements, prior patches,
         findings, related symbols).
      2. Run the agent loop: the model proposes MCP tool calls, the
         :class:`ToolExecutor` executes them against MCP server(s),
         results are fed back to the model, until the model produces
         a final answer containing its declared patch claim.
      3. Parse the claimed unified diffs and return one
         :class:`PatchRecord` per step file (multi-file aware).
      4. The engine validates the claim against snapshot + disk; a
         mismatch rolls the workspace back and retries.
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

    def apply(
        self, task_state: TaskState, step: PlanStep
    ) -> list[PatchRecord]:
        """Execute one plan step through the agent loop.

        Returns one :class:`PatchRecord` per declared file, carrying the
        model's claimed diff. Raises :class:`PatchError` if the step has
        no files, the agent loop fails, or the final answer has no
        parseable patch claim.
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
            "as needed. "
            + _CLAIM_INSTRUCTIONS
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

        try:
            answer = agent.run(step_prompt)
        except Exception as exc:
            raise PatchError(
                step.step_id, f"agent loop failed: {exc}"
            ) from exc

        try:
            claims = self._parse_claims(answer)
        except PatchError as exc:
            raise PatchError(step.step_id, exc.reason) from exc

        records: list[PatchRecord] = []
        for index, path in enumerate(step_files):
            claim = self._lookup_claim(claims, path)
            if not claim or not claim.strip():
                # Fail closed: without a declared change claim the engine
                # cannot distinguish a verified patch from an accidental
                # edit, so the validation step will reject this record.
                claim = f"(no diff claimed for {path})"
            records.append(
                PatchRecord(
                    patch_id=(
                        f"patch_{task_state.task_id}_{step.step_id}_"
                        f"{index}_{uuid.uuid4().hex[:6]}"
                    ),
                    path=path,
                    diff=claim,
                    step_id=step.step_id,
                    applied_at=time.time(),
                )
            )

        return records

    # ------------------------------------------------------------------
    # Claim parsing
    # ------------------------------------------------------------------

    @classmethod
    def _parse_claims(cls, answer: str) -> dict[str, str]:
        text = (answer or "").strip()
        if not text:
            raise PatchError(
                "unknown", "agent returned an empty answer with no patch claim"
            )

        try:
            parsed = extract_json_value(text)
        except JSONExtractionError as exc:
            raise PatchError("unknown", str(exc)) from exc

        if isinstance(parsed, list):
            raw_patches = parsed
        elif isinstance(parsed, dict):
            if isinstance(parsed.get("patches"), list):
                raw_patches = parsed["patches"]
            elif isinstance(parsed.get("patch"), dict):
                raw_patches = [parsed["patch"]]
            elif "path" in parsed and "diff" in parsed:
                raw_patches = [parsed]
            else:
                # Also accept a simple mapping of {path: diff}.
                raw_patches = [
                    {"path": path, "diff": diff}
                    for path, diff in parsed.items()
                    if isinstance(path, str) and isinstance(diff, str)
                ]
                if not raw_patches:
                    raise PatchError(
                        "unknown",
                        "patch claim JSON has no 'patches' list",
                    )
        else:
            raise PatchError(
                "unknown",
                "patch claim JSON must be an object or list",
            )

        claims: dict[str, str] = {}
        for entry in raw_patches:
            if not isinstance(entry, dict):
                continue
            path = entry.get("path")
            diff = entry.get("diff")
            if isinstance(path, str) and path.strip() and isinstance(diff, str):
                claims[cls._normalize_path(path)] = diff

        if not claims:
            raise PatchError("unknown", "patch claim listed no valid patches")
        return claims

    @staticmethod
    def _normalize_path(path: str) -> str:
        normalized = path.strip().replace("\\", "/")
        if normalized.startswith("./"):
            normalized = normalized[2:]
        return normalized

    @classmethod
    def _lookup_claim(cls, claims: dict[str, str], path: str) -> Optional[str]:
        normalized = cls._normalize_path(path)
        if normalized in claims:
            return claims[normalized]
        for key, diff in claims.items():
            if key.endswith(normalized) or normalized.endswith(key):
                return diff
        return None


def build_patch_handler(
    provider_name: str,
    model: str,
    executor: ToolExecutor,
    version_store: VersionStore,
    *,
    agent_config: Optional[AgentConfig] = None,
    base_url: Optional[str] = None,
) -> McPeanutPatchHandler:
    """Factory: build a :class:`McPeanutPatchHandler` from config values.

    Raises :class:`peanut_providers.ProviderError` if the provider
    cannot be constructed.  Callers catch this and fall back to
    ``NullPatchHandler``.
    """
    provider = create_provider(
        provider_name,
        ModelSettings(model=model, base_url=base_url),
    )
    return McPeanutPatchHandler(
        provider=provider,
        executor=executor,
        version_store=version_store,
        agent_config=agent_config,
    )
