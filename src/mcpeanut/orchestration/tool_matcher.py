from __future__ import annotations

from collections.abc import Sequence

from .models import PlanStep
from ..agent.messages import (
    ConversationMessage,
    NeutralToolCall,
    tool_result_message,
    user_message,
)
from ..agent.protocols import ProviderClient
from ..agent.tools import ToolDefinition
from ..logging import get_logger
from ..presentation import output

_TOOL_MATCHER_SYSTEM_PROMPT = """
You are a tool-calling assistant. Given one step of a larger
plan (and, if provided, context from earlier steps), call
exactly one tool that accomplishes this step. Do not respond
with plain text — always use a tool call.
""".strip()

_logger = get_logger("tool_matcher")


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
    ) -> list[ConversationMessage]:
        """Build the matcher's opening messages for one step.

        The system prompt is not one of them: it is passed to
        chat() out of band so each adapter can place it where
        its API wants it.
        """

        user_content = f"Step: {step.description}"

        if context_text:
            user_content = f"{context_text}\n\n{user_content}"

        return [user_message(user_content)]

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
            system=_TOOL_MATCHER_SYSTEM_PROMPT,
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
