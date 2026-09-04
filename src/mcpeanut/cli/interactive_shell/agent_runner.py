from mcpeanut.agent import run_agent, ToolRegistry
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

    def run(self, prompt: str) -> str:
        if self.orchestrator is not None:
            return self.orchestrator.run(prompt).answer

        return run_agent(
            model=self.model,
            prompt=prompt,
            mcp=self.mcp,
            tools=self.tools,
            max_iterations=self.max_iterations,
            context_length=self.context_length,
            max_output_tokens=self.max_output_tokens,
        )
