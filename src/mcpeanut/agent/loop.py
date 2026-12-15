from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from peanut_logging import get_logger
from peanut_core.stop import StopRequest

if TYPE_CHECKING:
    from .agent import Agent

_logger = get_logger("agent.loop")

StopReason = Literal["answer", "iteration_limit", "empty"]

_FINAL_ANSWER_NUDGE = (
    "You have reached the tool-call iteration limit. Provide your best "
    "final answer using the information already gathered. Do not call "
    "any more tools."
)


@dataclass(frozen=True, slots=True)
class AgentResult:
    """Structured outcome of one agent run.

    The loop no longer communicates termination by the shape of the
    returned string (a model could emit the literal limit message and
    be misclassified). Callers get the final text plus an explicit
    stop reason and the number of loop iterations spent.
    """

    content: str
    stop_reason: StopReason
    iterations: int
    run_id: str = ""


class AgentLoop:
    """Separated runner loop — Agent no longer owns iteration logic."""

    def __init__(self, agent: "Agent") -> None:
        self.agent = agent

    def run(
        self, stop: StopRequest | None = None, spinner: object | None = None
    ) -> AgentResult:
        agent = self.agent
        max_iterations = agent.config.max_iterations

        for iteration in range(max_iterations):
            if stop is not None:
                stop.raise_if_requested()

            response = agent._ask_model(spinner=spinner)
            if not (response.is_empty and not response.has_tool_calls):
                agent.conversation.add_message(
                    response.to_conversation_message()
                )
            if response.has_tool_calls:
                agent.tool_runner.run_tool_calls(
                    response,
                    agent.conversation,
                    stop=stop,
                )
                continue
            if not response.is_empty:
                return AgentResult(
                    content=response.content.strip(),
                    stop_reason="answer",
                    iterations=iteration + 1,
                )
            if self._is_last_iteration(iteration, max_iterations):
                _logger.warning(
                    "Model returned empty response on last iteration.",
                    extra={
                        "event": "agent_empty_last_iteration",
                        "iteration": iteration + 1,
                    },
                )
                return AgentResult(
                    content=self._empty_response_message(),
                    stop_reason="empty",
                    iterations=iteration + 1,
                )
            _logger.debug(
                "Model returned empty response; retrying.",
                extra={
                    "event": "agent_empty_retry",
                    "iteration": iteration + 1,
                },
            )
            self._request_response(agent)

        # The loop ended because every iteration produced tool calls.
        # Give the model one final, tool-free turn to synthesize what it
        # learned instead of discarding the work as an error string.
        return self._finish_after_iteration_limit(
            agent,
            max_iterations=max_iterations,
            stop=stop,
            spinner=spinner,
        )

    def _finish_after_iteration_limit(
        self,
        agent: "Agent",
        *,
        max_iterations: int,
        stop: StopRequest | None,
        spinner: object | None,
    ) -> AgentResult:
        if stop is not None:
            stop.raise_if_requested()

        agent.conversation.add_user(_FINAL_ANSWER_NUDGE)
        try:
            response = agent._ask_model(spinner=spinner, tools=())
        except Exception as exc:
            # A failed wrap-up call must not discard the whole run;
            # fall back to the explicit limit message.
            _logger.warning(
                "Final-answer turn after iteration limit failed.",
                extra={
                    "event": "agent_final_answer_failed",
                    "error": str(exc),
                },
            )
            return AgentResult(
                content=agent._iteration_limit_message(),
                stop_reason="iteration_limit",
                iterations=max_iterations,
            )

        if not response.is_empty:
            agent.conversation.add_message(
                response.to_conversation_message()
            )
            return AgentResult(
                content=response.content.strip(),
                stop_reason="iteration_limit",
                iterations=max_iterations,
            )

        _logger.warning(
            "Model returned no final answer after iteration limit.",
            extra={
                "event": "agent_final_answer_empty",
                "iterations": max_iterations,
            },
        )
        return AgentResult(
            content=agent._iteration_limit_message(),
            stop_reason="iteration_limit",
            iterations=max_iterations,
        )

    @staticmethod
    def _is_last_iteration(iteration: int, max_iterations: int) -> bool:
        return iteration >= max_iterations - 1

    @staticmethod
    def _empty_response_message() -> str:
        return "MCPeanut did not receive a usable response from the model."

    @staticmethod
    def _request_response(agent: "Agent") -> None:
        nudge = "Please provide a response to the user's request."
        messages = agent.conversation.messages
        if messages:
            last = messages[-1]
            if last.get("role") == "user" and last.get("content") == nudge:
                # Repeated empty replies should not stack identical
                # synthetic user turns into the conversation.
                return
        agent.conversation.add_user(nudge)
