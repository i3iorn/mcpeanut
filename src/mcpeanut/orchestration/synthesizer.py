from __future__ import annotations

from peanut_core.messages import user_message
from peanut_providers import ProviderClient
from peanut_core.runtime_context import with_runtime_context
from peanut_logging import get_logger
from mcpeanut.console.output import output
from mcpeanut.config import get_prompt
from .context import RunContext
from .models import Plan
from .prompt_blocks import delimited_block, result_tool_name

from .summarize import summarize_text

_logger = get_logger("synthesizer")

MAX_CONTEXT_CHARS = 10000
DEFAULT_PER_STEP_CHARS = 3000


def budget_for_context(
    context_length: int,
    max_output_tokens: int,
) -> tuple[int, int]:
    """Size synthesizer step-result budgets to the model's window.

    Small local models may expose a 2k-8k context; the old hardcoded
    10k-char / 3k-per-step budget could consume most of it before the
    prompt and answer. Returns ``(max_context_chars, per_step_chars)``
    using a conservative ~2.5 chars/token estimate of input headroom,
    never exceeding the historical defaults.
    """

    input_tokens = max(
        512, int(context_length) - max(0, int(max_output_tokens))
    )
    max_chars = max(1500, min(MAX_CONTEXT_CHARS, int(input_tokens * 2.5)))
    per_step = max(400, min(DEFAULT_PER_STEP_CHARS, max_chars // 3))
    return max_chars, per_step


class Synthesizer:
    """Composes the final answer from completed step results.

    A peer of Planner and ToolMatcher rather than a method on the
    Orchestrator: all three are "one model call with one job", and
    having two of them be modules while the third hid inside the
    harness made the pipeline harder to read than it is.
    """

    def __init__(
        self,
        provider: ProviderClient,
        *,
        max_context_chars: int | None = None,
        per_step_chars: int | None = None,
    ) -> None:
        self.provider = provider
        self.max_context_chars = (
            max_context_chars
            if max_context_chars is not None
            else MAX_CONTEXT_CHARS
        )
        self.per_step_chars = (
            per_step_chars
            if per_step_chars is not None
            else DEFAULT_PER_STEP_CHARS
        )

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

        # One rendering per step, attributed and delimited. This
        # used to build the same results three ways at once — a
        # bullet summary, a dependency-grouped regrouping, and a
        # structured-JSON block with 500-char previews — all of
        # it in one user string with the request, so the model
        # received tool output twice, unattributed, in the same
        # "voice" as the person. (The dependency graph went with
        # them: steps already ran in dependency order, so the
        # graph told the synthesizer nothing the results' own
        # order doesn't.)
        per_step_cap = self.per_step_chars
        fallback_cap = max(200, per_step_cap // 4)

        def render_step(step, result, cap: int) -> str:
            raw_text = result.text.strip() or "(no output)"
            return delimited_block(
                "step",
                summarize_text(raw_text, max_chars=cap),
                attrs={
                    "id": step.step_id,
                    "tool": result_tool_name(result),
                    "status": "succeeded" if result.success else "failed",
                    "description": step.description,
                },
            )

        completed = [
            (step, context.result_for(step.step_id, generation=generation))
            for step in plan.steps
        ]
        completed = [(s, r) for s, r in completed if r is not None]

        blocks = [render_step(s, r, per_step_cap) for s, r in completed]
        rendered = "\n".join(blocks)

        if len(rendered) > self.max_context_chars:
            output.verbosity(
                2,
                f"Total step output size ({len(rendered)}) exceeds "
                f"budget ({self.max_context_chars}); re-summarizing each "
                "step with a smaller cap.",
            )
            blocks = [
                render_step(s, r, fallback_cap) for s, r in completed
            ]
            rendered = "\n".join(blocks)

        output.verbosity(
            2,
            f"Synthesizing from {len(completed)} step result(s)."
        )

        # Plain-text fallback if the write-up call fails or comes
        # back empty: same steps, same order, no model involved.
        summaries_text = "\n".join(
            f"- {step.description}: "
            + summarize_text(
                result.text.strip() or "(no output)",
                max_chars=min(3000, per_step_cap),
            )
            for step, result in completed
        )

        messages = [
            user_message(
                delimited_block("user_request", prompt)
                + "\n\n"
                + delimited_block(
                    "step_results", rendered or "(no step produced output)"
                )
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
                system=with_runtime_context(get_prompt("synthesizer")),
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
