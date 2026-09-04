from __future__ import annotations

from .models import PlanStep, StepResult

# ============================================================
# Context passing between steps (Part 2.5)
# ============================================================
#
# The harness — not any model — is responsible for tracking
# multi-step state and injecting prior results into later
# steps' prompts.
#


class RunContext:
    """Tracks completed step results for one orchestration run."""

    def __init__(self) -> None:
        self._results: dict[str, StepResult] = {}

    def record(self, result: StepResult) -> None:
        self._results[result.step.step_id] = result

    def is_complete(self, step_id: str) -> bool:
        return step_id in self._results

    def result_for(self, step_id: str) -> StepResult | None:
        return self._results.get(step_id)

    def all_results(self) -> tuple[StepResult, ...]:
        return tuple(self._results.values())

    def render_for_step(
        self,
        step: PlanStep,
        *,
        max_chars: int,
    ) -> str:
        """
        Build the "previous step output" text injected into a
        dependent step's tool-matcher prompt.

        Example: "Step: check if the number is prime. Context:
        previous step rolled a 14." — this method builds the
        Context half.
        """

        if not step.depends_on:
            return ""

        lines: list[str] = []

        for dep_id in step.depends_on:

            dep_result = self._results.get(dep_id)

            if dep_result is None:
                # Should not happen if the caller only runs
                # steps whose dependencies are already complete,
                # but degrade gracefully rather than crash.
                lines.append(
                    f"- Step '{dep_id}': (no result available)"
                )
                continue

            text = dep_result.text.strip()

            if len(text) > max_chars:
                text = text[:max_chars] + "... (truncated)"

            status = "succeeded" if dep_result.success else "failed"

            lines.append(
                f"- Step '{dep_id}' ({status}): {text or '(empty output)'}"
            )

        return "Context from prior steps:\n" + "\n".join(lines)
