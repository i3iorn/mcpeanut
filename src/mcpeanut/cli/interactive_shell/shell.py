from urlps import URL

from mcpeanut.tools import ToolRegistry, ToolExecutor
from .agent_runner import AgentRunner
from .command_handler import CommandHandler
from .ntfy import DEFAULT_NTFY_SERVER, NtfyIO
from .session import InteractiveSession
from mcpeanut.feedback import FeedbackSink
from mcpeanut.orchestration import Orchestrator
from mcpeanut.output import output
from mcpeanut.providers import create_provider, ModelSettings
from mcpeanut.agent import Agent, AgentConfig
from mcpeanut.mcp_client import MCPServerManager


def interactive_shell(
    model: str,
    mcp: MCPServerManager,
    executor: ToolExecutor,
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
    stop_key: str = "escape",
) -> None:
    model_provider = create_provider(
        provider,
        ModelSettings(
            model=model,
            context_length=context_length,
            max_output_tokens=max_output_tokens,
        ),
    )

    agent = Agent(
        provider=model_provider,
        executor=executor,
        config=AgentConfig(max_iterations=max_iterations),
    )

    runner = AgentRunner(
        agent=agent,
        mcp=mcp,
        max_iterations=max_iterations,
        context_length=context_length,
        max_output_tokens=max_output_tokens,
        orchestrator=orchestrator,
    )

    commands = CommandHandler(
        provider=model_provider,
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
        agent=runner,
        commands=commands,
        columns=columns,
        show_banner=show_banner,
        prompt_source=prompt_source,
        response_sink=response_sink,
        stop_key=stop_key,
    )

    session.run()
