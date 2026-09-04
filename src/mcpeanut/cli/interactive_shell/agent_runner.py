from pydoc import resolve

from mcpeanut.agent import ToolRegistry
from mcpeanut.agent import Agent
from mcpeanut.agent.protocols import ProviderClient, ProviderConfig
from mcpeanut.agent.config import AgentConfig
from mcpeanut.mcp_client import MCPToolCaller
from mcpeanut.orchestration import Orchestrator


class AgentRunner:
    def __init__(
        self,
        model: str,
        mcp: MCPToolCaller,
        tools: ToolRegistry,
        max_iterations: int,
        context_length: int,
        max_output_tokens: int,
        orchestrator: Orchestrator | None,
    ):
        self.model = model
        self.mcp = mcp
        self.tools = tools
        self.max_iterations = max_iterations
        self.context_length = context_length
        self.max_output_tokens = max_output_tokens
        self.orchestrator = orchestrator

        _provider_client, _provider_config, *other = resolve_provider_classes()

        model_provider = _provider_client(
            _provider_config(
                model=model,
                context_length=context_length,
                max_output_tokens=max_output_tokens
            )
        )

        config = AgentConfig(
            max_iterations=max_iterations,
        )

        self.agent = Agent(
            provider=model_provider,
            tools=tools,
            mcp=mcp,
            config=config,
        )

    def run(self, prompt: str) -> str:
        if self.orchestrator is not None:
            return self.orchestrator.run(prompt).answer
        return self.agent.run(prompt)
