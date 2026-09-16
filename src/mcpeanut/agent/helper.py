from __future__ import annotations

from mcpeanut.providers import ModelSettings, create_provider
from mcpeanut.stop import StopRequest
from mcpeanut.tools import ToolExecutor

from .agent import Agent
from .config import AgentConfig


def run_agent(
    model: str,
    prompt: str,
    executor: ToolExecutor,
    max_iterations: int,
    context_length: int,
    max_output_tokens: int,
    provider: str,
    stop: StopRequest | None = None,
) -> str:
    """Run an MCPeanut runner for a single prompt."""

    client = create_provider(
        provider,
        ModelSettings(
            model=model,
            context_length=context_length,
            max_output_tokens=max_output_tokens,
        ),
    )


    agent = Agent(
        executor=executor,
        provider=client,
        config=AgentConfig(max_iterations=max_iterations),
    )

    return agent.run(prompt, stop=stop)
