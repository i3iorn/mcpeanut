from mcpeanut.agent import ToolRegistry
from mcpeanut.agent import Agent
from mcpeanut.agent.config import AgentConfig
from mcpeanut.agent.providers.ollama_client import OllamaClient, OllamaConfig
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

        # Constructed directly for now; Stage 3 routes this
        # through the provider factory so --provider is honoured.
        model_provider = OllamaClient(
            OllamaConfig(
                model=model,
                context_length=context_length,
                max_output_tokens=max_output_tokens,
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
