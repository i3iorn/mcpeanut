from mcpeanut.agent import Agent, ToolRegistry
from mcpeanut.agent.config import AgentConfig
from mcpeanut.agent.providers import ModelSettings, create_provider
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
        provider: str,
    ):
        self.model = model
        self.mcp = mcp
        self.tools = tools
        self.max_iterations = max_iterations
        self.context_length = context_length
        self.max_output_tokens = max_output_tokens
        self.orchestrator = orchestrator
        self.provider = provider

        model_provider = create_provider(
            provider,
            ModelSettings(
                model=model,
                context_length=context_length,
                max_output_tokens=max_output_tokens,
            ),
        )

        self.agent = Agent(
            provider=model_provider,
            tools=tools,
            mcp=mcp,
            config=AgentConfig(max_iterations=max_iterations),
        )

    def run(self, prompt: str) -> str:
        if self.orchestrator is not None:
            return self.orchestrator.run(prompt).answer
        return self.agent.run(prompt)
