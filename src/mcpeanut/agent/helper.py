from __future__ import annotations

from .tools import ToolRegistry
from .agent import Agent
from .config import AgentConfig
from .providers.ollama_client import OllamaClient, OllamaConfig
from ..mcp_client import MCPToolCaller


def run_agent(
    model: str,
    prompt: str,
    mcp: MCPToolCaller,
    tools: ToolRegistry,
    max_iterations: int,
    context_length: int,
    max_output_tokens: int,
) -> str:
    """Run an MCPeanut agent."""

    ollama = OllamaClient(
        OllamaConfig(
            model=model,
            context_length=context_length,
            max_output_tokens=max_output_tokens
        )
    )

    config = AgentConfig(
        max_iterations=max_iterations,
    )

    agent = Agent(
        provider=ollama,
        tools=tools,
        mcp=mcp,
        config=config,
    )

    return agent.run(
        prompt
    )
