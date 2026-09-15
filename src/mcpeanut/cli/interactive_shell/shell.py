from urlps import URL

from mcpeanut.agent.tools import ToolRegistry
from .agent_runner import AgentRunner
from .command_handler import CommandHandler
from .ntfy import DEFAULT_NTFY_SERVER, NtfyIO
from .session import InteractiveSession
from mcpeanut.feedback import FeedbackSink
from mcpeanut.orchestration import Orchestrator
from mcpeanut.presentation import output
from ...mcp_client.server_manager import MCPServerManager


def interactive_shell(
    model: str,
    mcp: MCPServerManager,
    tools: ToolRegistry,
    max_iterations: int,
    context_length: int,
    max_output_tokens: int,
    columns: int,
    show_banner: bool,
    provider: str,
    orchestrator: Orchestrator | None = None,
    feedback_sink: FeedbackSink | None = None,
    ntfy_topic: str | None = None,
    ntfy_server: URL | None = None,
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

    prompt_source = None
    response_sink = None

    if ntfy_topic:
        server = (
            ntfy_server.as_string()
            if ntfy_server is not None
            else DEFAULT_NTFY_SERVER
        )
        ntfy = NtfyIO(ntfy_topic, server=server)
        prompt_source = ntfy
        response_sink = ntfy.publish

        output.status(
            f"Listening for prompts on {ntfy.server}/{ntfy.topic} "
            "instead of the terminal."
        )

    session = InteractiveSession(
        agent=agent,
        commands=commands,
        columns=columns,
        show_banner=show_banner,
        prompt_source=prompt_source,
        response_sink=response_sink,
    )

    session.run()
