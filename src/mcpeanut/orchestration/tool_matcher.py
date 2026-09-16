from __future__ import annotations

from collections.abc import Sequence

from .models import PlanStep
from mcpeanut.messages import (
    ConversationMessage,
    NeutralToolCall,
    tool_result_message,
    user_message,
)
from mcpeanut.providers import ProviderClient
from mcpeanut.runtime_context import with_runtime_context
from mcpeanut.tools import ToolDefinition
from ..logging import get_logger
from mcpeanut.output import output
from mcpeanut.feedback import ask_feedback

_TOOL_MATCHER_SYSTEM_PROMPT = """
You are a tool-calling assistant. Given one step of a larger
plan (and, if provided, context from earlier steps), call
exactly one tool that accomplishes this step. Do not respond
with plain text — always use a tool call.
""".strip()

_logger = get_logger("tool_matcher")


def tool_matcher_system_prompt() -> str:
    """The system prompt every tool-matcher call is made with.

    Public because the evaluation harness replays recorded cases
    against this exact prompt: a copy there would silently drift
    from what the runner really sends, and the eval would stop
    measuring the thing being changed.
    """

    return with_runtime_context(_TOOL_MATCHER_SYSTEM_PROMPT)


class ToolMatcher:
    """
    Proposes a tool call for one plan step (Part 2.3, 2.5).

    This is deliberately a single-shot proposer: the retry loop
    that re-asks with correction feedback (validation failures
    AND execution failures share one budget) lives on the
    orchestrator, which owns the growing message history for a
    step across attempts.
    """

    def __init__(
        self,
        provider: ProviderClient
    ) -> None:

        self.provider = provider

    def initial_messages(
        self,
        step: PlanStep,
        *,
        context_text: str,
        user_request: str = "",
    ) -> list[ConversationMessage]:
        """Build the matcher's opening messages for one step.

        The system prompt is not one of them: it is passed to
        chat() out of band so each adapter can place it where
        its API wants it.

        `user_request` is the prompt the person actually typed.
        This stage is the one that picks the concrete tool and its
        arguments, but the step description it works from is the
        planner's paraphrase — so anything the planner compressed
        away (an exact filename, a path, a number, a qualifier) is
        unrecoverable here without the original wording. Including
        it costs one line and is the difference between calling a
        tool with the user's actual value and calling it with the
        planner's approximation of it.

        It is labelled as background and placed before the step so
        the step stays the instruction: the matcher must satisfy
        *this step*, not re-attempt the whole request.
        """

        sections: list[str] = []

        if user_request:
            sections.append(
                "The user's overall request (for context — "
                f"satisfy only the step below):\n{user_request}"
            )

        if context_text:
            sections.append(context_text)

        sections.append(f"Step: {step.description}")

        return [user_message("\n\n".join(sections))]

    def propose(
        self,
        step: PlanStep,
        tools: Sequence[ToolDefinition],
        messages: list[ConversationMessage],
        *,
        attempt: int,
        available_tool_names: list[str],
    ) -> NeutralToolCall | None:
        """
        Ask the model for one tool call, appending its reply to
        `messages` in place. Returns None if the model didn't
        propose a tool call.
        """

        output.verbosity(3,
            f"Matcher prompt ({step.step_id}): "
            f"{messages[-1]['content']}"
        )

        response = self.provider.chat(
            messages=messages,
            tools=tools,
            system=tool_matcher_system_prompt(),
        )

        ask_feedback(
            prompt=messages[-1]["content"] if messages else "",
            answer=response.content,
            model=self.provider.model,
        )

        messages.append(response.to_conversation_message())

        # This matcher is deliberately single-shot: exactly one
        # tool call per turn (see the class docstring). If the
        # model proposes more anyway, only the first is ever
        # executed — but every tool_calls entry on an assistant
        # turn must still get an answering tool message, or the
        # conversation becomes malformed for any provider that
        # enforces that pairing (Ollama doesn't, but this
        # shouldn't only work by accident of which provider is
        # selected). Closing out the rest also tells the model,
        # in-band, that the extra calls didn't run.
        if len(response.tool_calls) > 1:

            _logger.warning(
                "Tool matcher proposed multiple tool calls; only "
                "the first will be used.",
                extra={
                    "event": "tool_matcher_extra_calls_dropped",
                    "step_id": step.step_id,
                    "attempt": attempt,
                    "used_tool": response.tool_calls[0].name,
                    "dropped_tools": [
                        tc.name for tc in response.tool_calls[1:]
                    ],
                },
            )

            for extra_call in response.tool_calls[1:]:
                messages.append(
                    tool_result_message(
                        "This tool call was not executed: only one "
                        "tool call is allowed per turn, and the "
                        "first proposed call was used instead.",
                        tool_call_id=extra_call.id,
                        name=extra_call.name,
                    )
                )

        if response.has_tool_calls:
            matcher_summary =[tc.name for tc in response.tool_calls]
        else:
            matcher_summary = response.content

        output.verbosity(3, 
            f"Matcher response ({step.step_id}): {matcher_summary}"
        )

        _logger.debug(
            "Tool match attempt",
            extra = { "tool_match_context": {
                "step_id": step.step_id,
                "attempt": attempt,
                "available_tools": available_tool_names,
                "model_output": (
                    {
                        "name": response.tool_calls[0].name,
                        "arguments": response.tool_calls[0].arguments,
                    }
                    if response.has_tool_calls
                    else None
                )}
            }
        )

        if not response.has_tool_calls:
            return None

        return response.tool_calls[0]
