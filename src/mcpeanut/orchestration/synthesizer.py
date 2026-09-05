from __future__ import annotations

from ..agent.messages import user_message
from ..agent.protocols import ProviderClient
from ..agent.runtime_context import with_runtime_context
from ..logging import get_logger
from ..presentation import output
from .context import RunContext
from .models import Plan

_logger = get_logger("synthesizer")

_SYNTHESIZER_SYSTEM_PROMPT = (
    "You write the final answer to the user based only on the "
    "completed step results below. Be concise and do not invent "
    "information that isn't in the step results."
)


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

            step_summaries.append(
                f"- {step.description}: {result.text.strip() or '(no output)'}"
            )

        messages = [
            user_message(
                f"User request: {prompt}\n\n"
                "Completed steps:\n" + "\n".join(step_summaries)
            ),
        ]

        output.verbosity(2,
            f"Synthesizing from {len(step_summaries)} step result(s)."
        )
        output.verbosity(3,
            f"Synthesis prompt: {messages[-1]['content']}"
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

        return "\n".join(step_summaries) or (
            "The request completed but produced no output."
        )

