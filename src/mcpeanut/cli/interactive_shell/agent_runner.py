from mcpeanut.agent import Agent, ToolRegistry
from mcpeanut.agent.config import AgentConfig
from mcpeanut.agent.providers import ModelSettings, create_provider
from mcpeanut.logging import get_logger
from mcpeanut.mcp_client import MCPToolCaller
from mcpeanut.orchestration import Orchestrator

_logger = get_logger("interactive_shell.agent_runner")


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

        self.agent = self._build_agent(model)

    def _build_agent(self, model: str) -> Agent:

        model_provider = create_provider(
            self.provider,
            ModelSettings(
                model=model,
                context_length=self.context_length,
                max_output_tokens=self.max_output_tokens,
            ),
        )

        return Agent(
            provider=model_provider,
            tools=self.tools,
            mcp=self.mcp,
            config=AgentConfig(max_iterations=self.max_iterations),
        )

    def switch_model(self, new_model: str) -> None:
        """
        Point the plain-agent loop at a different model.

        Not supported in orchestrated mode: the orchestrator builds
        up to three separate provider clients (planner, tool
        matcher, synthesizer) at construction time, and a bare model
        name has no way to say which of those a caller means to
        replace.

        The existing conversation history is preserved across the
        switch — this changes which model answers the next turn,
        not the fact that it's still the same ongoing conversation.
        """

        if self.orchestrator is not None:
            raise ValueError(
                "Switching models isn't supported in --orchestrate "
                "mode: the planner, tool matcher, and synthesizer "
                "each use their own model."
            )

        previous_model = self.model
        new_agent = self._build_agent(new_model)
        new_agent.conversation = self.agent.conversation

        self.agent = new_agent
        self.model = new_model

        _logger.info(
            "Switched model.",
            extra={
                "event": "model_switched",
                "previous_model": previous_model,
                "new_model": new_model,
            },
        )

    def run(self, prompt: str) -> str:
        if self.orchestrator is not None:
            return self.orchestrator.run(prompt).answer
        return self.agent.run(prompt)
