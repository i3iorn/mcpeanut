from __future__ import annotations

from typing import TYPE_CHECKING

from peanut_logging import get_logger
from peanut_core.stop import StopRequest

if TYPE_CHECKING:
    from .agent import Agent

_logger = get_logger("agent.loop")


class AgentLoop:
    """Separated runner loop — Agent no longer owns iteration logic."""

    def __init__(self, agent: "Agent") -> None:
        self.agent = agent

    def run(self, stop: StopRequest | None = None, spinner: object | None = None) -> str:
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
                    response, agent.conversation
                )
                continue
            if not response.is_empty:
                return response.content.strip()
            if self._is_last_iteration(iteration, max_iterations):
                _logger.warning(
                    "Model returned empty response on last iteration.",
                    extra={
                        "event": "agent_empty_last_iteration",
                        "iteration": iteration + 1,
                    },
                )
                return self._empty_response_message()
            _logger.debug(
                "Model returned empty response; retrying.",
                extra={
                    "event": "agent_empty_retry",
                    "iteration": iteration + 1,
                },
            )
            self._request_response(agent)
        return agent._iteration_limit_message()

    @staticmethod
    def _is_last_iteration(iteration: int, max_iterations: int) -> bool:
        return iteration >= max_iterations - 1

    @staticmethod
    def _empty_response_message() -> str:
        return "MCPeanut did not receive a usable response from the model."

    @staticmethod
    def _request_response(agent: "Agent") -> None:
        agent.conversation.add_user(
            "Please provide a response to the user's request."
        )
