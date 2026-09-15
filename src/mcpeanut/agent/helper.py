from __future__ import annotations

from .agent import Agent
from .config import AgentConfig
from .providers import ModelSettings, create_provider
from .tools import ToolRegistry, ToolExecutor
from ..mcp_client.server_manager import MCPServerManager


def run_agent(
    model: str,
    prompt: str,
    executor: ToolExecutor,
    max_iterations: int,
    context_length: int,
    max_output_tokens: int,
    provider: str,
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

    return agent.run(prompt)
