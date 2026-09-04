from mcpeanut.agent.tools import ToolRegistry
from .agent_runner import AgentRunner
from .command_handler import CommandHandler
from .session import InteractiveSession
from mcpeanut.feedback import FeedbackSink
from mcpeanut.mcp_client import MCPToolCaller
from mcpeanut.orchestration import Orchestrator


def interactive_shell(
    model: str,
    mcp: MCPToolCaller,
    tools: ToolRegistry,
    max_iterations: int,
    context_length: int,
    max_output_tokens: int,
    columns: int,
    show_banner: bool,
    provider: str,
    orchestrator: Orchestrator | None = None,
    feedback_sink: FeedbackSink | None = None,
) -> None:

    agent = AgentRunner(
        model=model,
        mcp=mcp,
        tools=tools,
        max_iterations=max_iterations,
        context_length=context_length,
        max_output_tokens=max_output_tokens,
        orchestrator=orchestrator,
        provider=provider,
    )

    commands = CommandHandler(
        model=model,
        tools=tools,
        columns=columns,
        show_banner=show_banner,
        feedback_sink=feedback_sink,
    )

    session = InteractiveSession(
        agent=agent,
        commands=commands,
        columns=columns,
        show_banner=show_banner,
    )

    session.run()
