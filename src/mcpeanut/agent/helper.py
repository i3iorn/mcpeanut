from __future__ import annotations

from .agent import Agent
from .config import AgentConfig
from .providers import ModelSettings, create_provider
from .tools import ToolRegistry
from ..mcp_client import MCPToolCaller


def run_agent(
    model: str,
    prompt: str,
    mcp: MCPToolCaller,
    tools: ToolRegistry,
    max_iterations: int,
    context_length: int,
    max_output_tokens: int,
    provider: str,
) -> str:
    """Run an MCPeanut agent for a single prompt."""

    client = create_provider(
        provider,
        ModelSettings(
            model=model,
            context_length=context_length,
            max_output_tokens=max_output_tokens,
        ),
    )

    agent = Agent(
        provider=client,
        tools=tools,
        mcp=mcp,
        config=AgentConfig(max_iterations=max_iterations),
    )

    return agent.run(prompt)
