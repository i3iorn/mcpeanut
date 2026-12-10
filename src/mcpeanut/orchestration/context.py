from __future__ import annotations

from .models import PlanStep, StepResult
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

        Example: "Step: check if the number is prime. Context:
        previous step rolled a 14." — this method builds the
        Context half.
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

        lines: list[str] = []

        # Include dependency results first, then any other completed
        # results from this generation so the matcher always sees
        # useful state where it can matter.
        dep_ids = set(step.depends_on)
        for dep_id in step.depends_on:

            dep_result = self._results.get((generation, dep_id))

            if dep_result is None:
                # Should not happen if the caller only runs
                # steps whose dependencies are already complete,
                # but degrade gracefully rather than crash.
                lines.append(
                    f"- Step '{dep_id}': (no result available)"
                )
                continue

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

            lines.append(
                f"- Step '{dep_id}' ({status}): {text or '(empty output)'}"
            )

        # Include other completed steps from this generation so
        # the matcher always sees useful run state.
        for sid, res in previous_results:
            if sid in dep_ids:
                continue
            raw_text = res.text.strip()
            summarized = summarize_text(raw_text, max_chars=max_chars)
            status = "succeeded" if res.success else "failed"
            lines.append(
                f"- Step '{res.step.description}' ({status}): {summarized or '(empty output)'}"
            )

        return "Context from prior steps:\n" + "\n".join(lines)
