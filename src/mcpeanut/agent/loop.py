from __future__ import annotations

from typing import TYPE_CHECKING

from mcpeanut.logging import get_logger
from mcpeanut.stop import StopRequest

if TYPE_CHECKING:
    from .agent import Agent

_logger = get_logger("agent.loop")


class AgentLoop:
    """Separated runner loop — Agent no longer owns iteration logic."""

    def __init__(self, agent: "Agent") -> None:
        self.agent = agent

    def run(self, stop: StopRequest | None = None, spinner: object | None = None) -> str:
        agent = self.agent
        for iteration in range(agent.config.max_iterations):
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
            if agent._is_last_iteration(iteration):
                return agent._empty_response_message()
            agent._request_response()
        return agent._iteration_limit_message()
