from __future__ import annotations

from mcpeanut.messages import user_message
from mcpeanut.providers import ProviderClient
from mcpeanut.runtime_context import with_runtime_context
from ..logging import get_logger
from mcpeanut.output import output
from .context import RunContext
from .models import Plan
import json

from .summarize import summarize_text

_logger = get_logger("synthesizer")

_SYNTHESIZER_SYSTEM_PROMPT = (
    "You write the final answer to the user based only on the "
    "completed step results below. Be concise and do not invent "
    "information that isn't in the step results."
)

MAX_CONTEXT_CHARS = 10000


class Synthesizer:
    """Composes the final answer from completed step results.

    A peer of Planner and ToolMatcher rather than a method on the
    Orchestrator: all three are "one model call with one job", and
    having two of them be modules while the third hid inside the
    harness made the pipeline harder to read than it is.
    """

    def __init__(self, provider: ProviderClient) -> None:
        self.provider = provider

    def synthesize(
        self,
        prompt: str,
        plan: Plan,
        context: RunContext,
        *,
        generation: int,
    ) -> str:
        """Compose a final natural-language answer from step results.

        `generation` selects the plan attempt `plan` belongs to —
        needed because `context` accumulates every attempt, and a
        revised plan can reuse an id an earlier, abandoned attempt
        already used (see RunContext).
        """

        step_summaries = []

        for step in plan.steps:

            result = context.result_for(step.step_id, generation=generation)

            if result is None:
                continue

            raw_text = result.text.strip() or "(no output)"
            # If output exceeds budget, summarize it structurally
            summarized = summarize_text(raw_text, max_chars=3000)
            step_summaries.append(
                f"- {step.description}: {summarized}"
            )

        # Group by dependency groups for better model attention.
        independent = [
            s for s in step_summaries
            if any(
                step.depends_on == () for step in plan.steps
                if f"- {step.description}" in s
            )
        ]
        # Rebuild summaries grouped by dependency status.
        grouped_summaries = []
        if independent:
            grouped_summaries.append("Independent steps:\n" + "\n".join(independent))
        dependent = [
            s for s in step_summaries if s not in independent
        ]
        if dependent:
            grouped_summaries.append("Dependent steps:\n" + "\n".join(dependent))
        summaries_text = "\n\n".join(grouped_summaries)
        total_chars = len(summaries_text)

        output.verbosity(2,
            f"Synthesizing from {len(step_summaries)} step result(s)."
        )
        if total_chars > MAX_CONTEXT_CHARS:
            output.verbosity(
                2,
                f"Total step output size ({total_chars}) exceeds budget; "
                "individual results summarized with summarize_text."
            )

        # Build compact dependency graph for context
        dependency_graph = "; ".join(
            f"{step.step_id} -> {', '.join(step.depends_on) or '[]'}"
            for step in plan.steps
        )

        structured_results = [
            {
                "step_id": step.step_id,
                "description": step.description,
                "depends_on": list(step.depends_on),
                "success": result is not None and result.success,
                "output_preview": summarize_text(
                    (result.text if result else "")[:500], max_chars=500
                ),
            }
            for step in plan.steps
            for result in [context.result_for(step.step_id, generation=generation)]
            if result is not None
        ]

        structured_block = json.dumps(structured_results, indent=2)

        if total_chars > MAX_CONTEXT_CHARS:
            output.verbosity(
                2,
                f"Total step output size ({total_chars}) exceeds budget; "
                "individual results summarized with summarize_text."
            )
            context_payload = (
                f"***CONTEXT TRUNCATED***\n"
                f"Plan dependency graph: {dependency_graph}\n\n"
                f"{summaries_text}\n\n"
                f"***STRUCTURED RESULTS***\n{structured_block}\n"
                f"***END TRUNCATED*** (budget ~{MAX_CONTEXT_CHARS//4} tokens)"
            )
        else:
            context_payload = (
                f"Plan dependency graph: {dependency_graph}\n\n"
                "Completed steps:\n" + summaries_text
                + f"\n\n***STRUCTURED RESULTS***\n{structured_block}"
            )

        messages = [
            user_message(
                f"User request: {prompt}\n\n"
                f"{context_payload}"
            ),
        ]

        output.verbosity(3,
            f"Synthesis prompt length: {len(messages[-1]['content'])} chars"
        )

        answer = ""

        try:
            response = self.provider.chat(
                messages=messages,
                tools=(),
                system=with_runtime_context(_SYNTHESIZER_SYSTEM_PROMPT),
            )

            output.verbosity(3,
                f"Synthesizer response: {response.content}"
            )

            answer = response.content.strip()

        except Exception as exc:

            # Every step already succeeded by the time we get
            # here; losing that because the final write-up call
            # happened to fail would report a working run as a
            # crash. Fall back to the raw step summaries the same
            # way an empty synthesizer reply already does below.
            output.verbosity(1, f"Synthesis failed: {exc}")

            _logger.warning(
                "Synthesizer request failed; falling back to "
                "step summaries.",
                extra={
                    "event": "synthesizer_request_failed",
                    "error": str(exc),
                },
                exc_info=True,
            )

        if answer:
            return answer

        return summaries_text or (
            "The request completed but produced no output."
        )
