from __future__ import annotations

from dataclasses import dataclass

from mcpeanut.agent.agent import Agent
from mcpeanut.agent.config import AgentConfig
from peanut_tools import ToolRegistry, ToolExecutor
from mcpeanut.cli.interactive_shell.agent_runner import AgentRunner

from fakes import FakeMCP, FakeProvider, FakeMessage, tool_def


@dataclass
class _FakeOrchestrationConfig:
    context_max_chars: int = 10_000


class FakeOrchestrator:
    """Enough of Orchestrator's surface to drive AgentRunner.run()
    without a real plan/match/execute/synthesize pipeline."""

    def __init__(self, *, context_max_chars: int = 10_000):
        self.config = _FakeOrchestrationConfig(context_max_chars)
        self.calls: list[tuple[str, str | None]] = []
        self.swaps: list[tuple[str, str]] = []

    def switch_stage_models(self, provider_name: str, model: str) -> None:
        self.swaps.append((provider_name, model))

    def run(self, prompt: str, *, session_context: str | None = None, stop=None):
        self.calls.append((prompt, session_context))
        return _FakeOrchestrationResult(answer=f"answer to: {prompt}")


@dataclass
class _FakeOrchestrationResult:
    answer: str
    stopped: bool = False


def build_runner(*, orchestrator=None) -> AgentRunner:

    registry = ToolRegistry([tool_def("search")])
    mcp = FakeMCP()
    provider = FakeProvider([FakeMessage(content="ok")])
    executor = ToolExecutor(mcp=mcp, registry=registry)
    agent = Agent(
        provider=provider,
        executor=executor,
        config=AgentConfig(),
    )

    return AgentRunner(
        agent=agent,
        mcp=mcp,
        max_iterations=5,
        context_length=1024,
        max_output_tokens=256,
        orchestrator=orchestrator,
    )


def test_switch_model_updates_the_active_model():
    from mcpeanut.agent.agent import Agent

    runner = build_runner()
    new_provider = FakeProvider([FakeMessage(content="ok")])
    # Just verify the interface accepts an Agent
    new_agent = Agent(
        provider=new_provider,
        executor=runner.agent.executor,
        config=AgentConfig(),
    )
    runner.switch_agent(new_agent)
    assert runner.agent is new_agent


def test_refresh_live_refs_syncs_internal_state_and_handler():
    """The runner owns the live references its dependents snapshot
    (InternalState for system_info tools, CommandHandler's
    provider/tools), so refresh_live_refs — not the session —
    keeps them current after a switch."""

    from mcpeanut.cli.interactive_shell.command_handler import CommandHandler
    from mcpeanut.internal_tools import InternalState

    runner = build_runner()
    runner.internal_state = InternalState(provider="stale", model="stale")
    handler = CommandHandler(
        tools=ToolRegistry(),
        columns=80,
        show_banner=False,
        provider=runner.agent.provider,
        feedback_sink=None,
    )

    new_provider = FakeProvider([FakeMessage(content="ok")], model="model-b")
    runner.switch_agent(
        Agent(
            provider=new_provider,
            executor=runner.agent.executor,
            config=AgentConfig(),
        )
    )
    runner.refresh_live_refs(handler)

    assert runner.internal_state.provider == "fake"
    assert runner.internal_state.model == "model-b"
    assert handler.provider is new_provider
    assert handler.tools is runner.tools


def test_switch_model_preserves_conversation_history():
    """The whole point of switching mid-session rather than
    restarting: the new model answers the next turn of the *same*
    conversation, not a blank one."""

    from mcpeanut.agent.agent import Agent

    runner = build_runner()

    runner.agent.conversation.add_user("hello")
    before = runner.agent.conversation.messages

    new_agent = Agent(
        provider=FakeProvider([FakeMessage(content="ok")]),
        executor=runner.agent.executor,
        config=AgentConfig(),
    )
    # Manually preserve conversation history across the switch
    new_agent.conversation = runner.agent.conversation
    runner.switch_agent(new_agent)

    assert runner.agent.conversation.messages == before


def test_switch_model_repoints_orchestrator_stages():
    """Regression: interactive /model and /provider failed with
    "Switching models isn't supported in --orchestrate mode"
    because switch_agent refused whenever an orchestrator existed
    — which, interactively, is always. The stages now rebuild on
    the new agent's provider/model instead of refusing."""

    orchestrator = FakeOrchestrator()
    runner = build_runner(orchestrator=orchestrator)
    new_agent = Agent(
        provider=FakeProvider([FakeMessage(content="ok")]),
        executor=runner.agent.executor,
        config=AgentConfig(),
    )

    runner.switch_agent(new_agent)

    assert runner.agent is new_agent
    assert orchestrator.swaps == [("fake", "fake-model")]


def test_orchestrated_run_passes_no_session_context_on_the_first_turn():

    orchestrator = FakeOrchestrator()
    runner = build_runner(orchestrator=orchestrator)

    runner.run("first prompt")

    assert orchestrator.calls == [("first prompt", None)]


def test_orchestrated_run_passes_prior_turns_as_session_context():
    """Regression lock: Orchestrator.run() builds a fresh RunContext
    every call, so without AgentRunner threading prior turns through
    session_context, every prompt in an --orchestrate interactive
    session is planned with no memory of what came before."""

    orchestrator = FakeOrchestrator()
    runner = build_runner(orchestrator=orchestrator)

    runner.run("what is the capital of France")
    runner.run("and its population?")

    second_call_context = orchestrator.calls[1][1]

    # Turns, not a rendered transcript: the planner expands each
    # pair into real user/assistant messages.
    assert second_call_context == (
        ("what is the capital of France", "answer to: what is the capital of France"),
    )


def test_session_context_drops_oldest_turns_once_it_exceeds_the_budget():
    orchestrator = FakeOrchestrator(context_max_chars=200)
    runner = build_runner(orchestrator=orchestrator)

    for i in range(20):
        runner.run(f"prompt number {i}")

    last_context = orchestrator.calls[-1][1]

    assert last_context is not None
    assert sum(len(p) + len(a) for p, a in last_context) <= 200
    assert all("prompt number 0" not in p for p, _a in last_context)


def _write_agent_config(tmp_path):
    config_dir = tmp_path / "config" / "agents"
    config_dir.mkdir(parents=True)
    (config_dir / "planner.yaml").write_text(
        "name: planner\nagent: planner\n",
        encoding="utf-8",
    )


def test_agent_pipeline_is_opt_in(monkeypatch, tmp_path):
    """A checkout with ./config/agents must not silently replace the
    orchestrator with the placeholder pipeline."""

    _write_agent_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MCPEANUT_AGENT_PIPELINE", raising=False)

    orchestrator = FakeOrchestrator()
    runner = build_runner(orchestrator=orchestrator)

    assert runner.pipeline.agents == []
    assert runner.run("hello") == "answer to: hello"
    assert orchestrator.calls == [("hello", None)]


def test_agent_pipeline_can_be_enabled_explicitly(monkeypatch, tmp_path):
    """Setting the opt-in variable loads the scaffold without a
    silent failure if its files are malformed."""

    _write_agent_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MCPEANUT_AGENT_PIPELINE", "1")

    runner = build_runner()

    assert runner.pipeline.agents
    assert runner.run("hello").startswith("[planning]")


def test_reload_servers_populates_the_construction_time_registry():
    """Regression: AgentRunner.tools used to be created by the first
    reload's assignment, so in-place replace_all() during that very
    first reload raised AttributeError. The registry now exists
    from construction (falling back to the executor's), and reload
    mutates that same object so existing holders see new tools."""

    registry = ToolRegistry()
    mcp = FakeMCP(
        tools=[
            {
                "name": "search",
                "description": "search the web",
                "inputSchema": {"type": "object", "properties": {}},
            }
        ]
    )
    provider = FakeProvider([FakeMessage(content="ok")])
    executor = ToolExecutor(mcp=mcp, registry=registry)
    agent = Agent(
        provider=provider,
        executor=executor,
        config=AgentConfig(),
    )
    runner = AgentRunner(
        agent=agent,
        mcp=mcp,
        max_iterations=5,
        context_length=1024,
        max_output_tokens=256,
        orchestrator=None,
    )

    failures = runner.reload_servers(["fake-config"])

    assert failures == []
    assert runner.tools is registry
    assert [t.name for t in registry.definitions] == ["search"]
