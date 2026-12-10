from __future__ import annotations

from .models import PlanStep, StepResult
from .prompt_blocks import delimited_block, result_tool_name
from .summarize import summarize_text
from peanut_logging import get_logger

_logger = get_logger("orchestration.context")

# ============================================================
# Context passing between steps (Part 2.5)
# ============================================================
#
# The harness — not any model — is responsible for tracking
# multi-step state and injecting prior results into later
# steps' prompts.
#


class RunContext:
    """Tracks completed step results for one orchestration run.

    Results are keyed by (generation, step_id) rather than bare
    step_id. A single plan attempt only ever reads and writes at
    the default generation (0) — the ids within one plan are
    already unique, so a caller scoped to one attempt (Orchestrator
    passes a fresh RunContext per attempt for exactly this reason)
    never needs anything else.

    The generation only matters to the *accumulating* RunContext
    that survives across replans: a revised plan is free to reuse
    an id an earlier, abandoned plan already used (planner-chosen
    ids are short and not namespaced), and without this, recording
    the new plan's result would silently overwrite the old one —
    corrupting OrchestrationResult.step_results, the run's own
    audit trail, for anyone inspecting it afterward.
    """

    def __init__(self) -> None:
        self._results: dict[tuple[int, str], StepResult] = {}

    def record(self, result: StepResult, *, generation: int = 0) -> None:

        _logger.debug(
            "Recording step result.",
            extra={
                "event": "run_context_record",
                "step_id": result.step.step_id,
                "generation": generation,
                "success": result.success,
            },
        )

        self._results[(generation, result.step.step_id)] = result

    def is_complete(self, step_id: str, *, generation: int = 0) -> bool:
        return (generation, step_id) in self._results

    def result_for(
        self,
        step_id: str,
        *,
        generation: int = 0,
    ) -> StepResult | None:
        return self._results.get((generation, step_id))

    def all_results(self) -> tuple[StepResult, ...]:
        return tuple(self._results.values())

    def render_for_step(
        self,
        step: PlanStep,
        *,
        max_chars: int,
        generation: int = 0,
    ) -> str:
        """
        Build the "previous step output" text injected into a
        dependent step's tool-matcher prompt.

        Each prior result is a ``<step>`` block attributed with
        its id, the tool that produced it, its status, and its
        description, all inside one ``<prior_step_results>``
        wrapper. The attribution is the point: previously these
        rendered as unattributed ``- Step 'x': {output}`` lines
        (and, for non-dependencies, by description instead of id),
        so the matcher received tool output with no visible
        source — the exact ambiguity that makes a small model
        treat a tool's returned text as something the user said.
        """

        # Always provide context when it can matter: either the
        # step has dependencies, or there are previous results in
        # this generation that provide useful state.
        previous_results = [
            (step_id, result)
            for (gen, step_id), result in self._results.items()
            if gen == generation and result is not None
        ]

        if not step.depends_on and not previous_results:
            return ""

        blocks: list[str] = []

        def render_block(step_id: str, dep_result: StepResult | None) -> str:
            if dep_result is None:
                # Should not happen if the caller only runs
                # steps whose dependencies are already complete,
                # but degrade gracefully rather than crash.
                return delimited_block(
                    "step",
                    "(no result available)",
                    attrs={"id": step_id, "status": "missing"},
                )

            raw_text = dep_result.text.strip()
            text = summarize_text(raw_text, max_chars=max_chars)
            if len(raw_text) > max_chars:
                _logger.info(
                    "Oversized tool result summarized.",
                    extra={
                        "event": "oversized_tool_result",
                        "step_id": dep_result.step.step_id,
                        "original_chars": len(raw_text),
                        "budget_chars": max_chars,
                        "token_estimate": len(raw_text) // 4,
                    },
                )

            status = "succeeded" if dep_result.success else "failed"

            return delimited_block(
                "step",
                text or "(empty output)",
                attrs={
                    "id": step_id,
                    "tool": result_tool_name(dep_result),
                    "status": status,
                    "description": dep_result.step.description,
                },
            )

        # Include dependency results first, then any other completed
        # results from this generation so the matcher always sees
        # useful state where it can matter.
        dep_ids = set(step.depends_on)
        for dep_id in step.depends_on:
            blocks.append(
                render_block(dep_id, self._results.get((generation, dep_id)))
            )

        for sid, res in previous_results:
            if sid not in dep_ids:
                blocks.append(render_block(sid, res))

        return delimited_block("prior_step_results", "\n".join(blocks))
