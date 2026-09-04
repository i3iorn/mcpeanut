from mcpeanut.agent import Agent, ToolRegistry
from mcpeanut.agent.ollama_client import OllamaClient, OllamaConfig
from mcpeanut.agent.runner import AgentConfig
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

        self.agent = Agent(
            ollama=ollama,
            tools=tools,
            mcp=mcp,
            config=config,
        )

    def run(self, prompt: str) -> str:
        if self.orchestrator is not None:
            return self.orchestrator.run(prompt).answer
        return self.agent.run(prompt)
