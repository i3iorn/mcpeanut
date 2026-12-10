from __future__ import annotations

import logging
from types import SimpleNamespace

from mcpeanut.cli.interactive_shell.commands import CommandResult, CommandState
from mcpeanut.cli.interactive_shell.ntfy import STOP_TOKEN
from mcpeanut.cli.interactive_shell.session import InteractiveSession
from mcpeanut.internal_tools import InternalState
from peanut_core.stop import StopRequested, StopRequest
from peanut_providers import ModelSettings


class FakeMcp:
    """A minimal stand-in for MCPServerManager: just the load_servers()
    surface _apply_state's /reload handling calls."""

    def __init__(self):
        self.load_calls: list[list] = []
        self.raise_on_load: Exception | None = None

    def load_servers(self, configs: list) -> None:
        self.load_calls.append(configs)
        if self.raise_on_load is not None:
            raise self.raise_on_load


class FakeAgentRunner:
    """A minimal stand-in for AgentRunner: just enough surface for
    InteractiveSession's own logic, none of the real provider/tool
    plumbing."""

    def __init__(self):
        self.model = "model-a"
        self.agent = self  # facade compatibility
        self.provider = SimpleNamespace(
            provider_name="ollama",
            model="model-a",
            models=["model-a", "model-b"],
            config=ModelSettings(
                model="model-a", context_length=1024, max_output_tokens=256
            ),
        )
        self.context_length = 1024
        self.max_output_tokens = 256
        self.switch_calls: list[str] = []
        self.raise_on_switch: Exception | None = None
        self.raise_on_run: Exception | None = None
        self.mcp = FakeMcp()
        self._turn_history: list[tuple[str, str]] = []
        self.internal_state = None
        self.refresh_calls: list = []

    def with_new_model(self, requested_model: str):
        new_agent = FakeAgentRunner()
        new_agent.model = requested_model
        new_agent.agent = new_agent
        return new_agent

    def with_new_provider(self, provider_client):
        new_agent = FakeAgentRunner()
        new_agent.model = provider_client.model
        new_agent.agent = new_agent
        new_agent.provider = provider_client
        return new_agent

    def switch_agent(self, agent) -> None:
        if hasattr(self, 'raise_on_switch') and self.raise_on_switch is not None:
            raise self.raise_on_switch
        if hasattr(agent, 'model'):
            self.switch_calls.append(agent.model)
            self.model = agent.model
        # Like the real AgentRunner: the runner now points at the
        # new agent (and its provider client).
        self.agent = agent
        provider = getattr(agent, "provider", None)
        if provider is not None:
            self.provider = provider

    def get_model_name(self) -> str:
        return self.model

    def get_registered_tools(self) -> tuple:
        return ()

    def get_tool_registry(self):
        return None

    def update_registry(self, registry) -> None:
        pass

    def reload_servers(self, configs: list) -> list:
        return self.mcp.load_servers(configs) or []

    def refresh_live_refs(self, handler=None) -> None:
        """Mirror of AgentRunner.refresh_live_refs for the facade:
        sync InternalState from the live provider and re-point a
        duck-typed handler's snapshots."""
        self.refresh_calls.append(handler)
        state = getattr(self, "internal_state", None)
        if state is not None:
            state.provider = self.provider.provider_name
            state.model = self.provider.model
        if handler is not None:
            if hasattr(handler, "provider"):
                handler.provider = self.provider
            tools = getattr(self, "tools", None)
            if tools is not None and hasattr(handler, "tools"):
                handler.tools = tools

    def run(self, prompt: str, *, stop: StopRequest | None = None, use_orchestrator: bool = True) -> str:
        self.last_use_orchestrator = use_orchestrator
        if self.raise_on_run is not None:
            raise self.raise_on_run
        return f"answer to: {prompt}"


class FakeCommandHandler:
    """Always passes the prompt straight to the runner — enough to
    drive InteractiveSession.run() through the runner-run path
    without a real CommandHandler."""

    def handle(self, prompt, last_answer, *, context_length, max_output_tokens, turn_history=None):
        return CommandResult(handled=False, pass_to_agent=True)


def build_session() -> tuple[InteractiveSession, FakeAgentRunner]:

    agent = FakeAgentRunner()
    session = InteractiveSession(
        agent=agent, commands=None, columns=80, show_banner=False
    )
    return session, agent


def test_apply_state_switches_the_model_on_success(capsys):

    session, agent = build_session()

    session._apply_state(CommandResult(handled=True, state=CommandState(model="model-b")))

    assert agent.switch_calls == ["model-b"]
    assert agent.model == "model-b"
    assert "Switched to model: model-b" in capsys.readouterr().err


def test_apply_state_reports_a_failed_switch_without_raising(capsys):

    session, agent = build_session()
    agent.raise_on_switch = ValueError("not supported in --orchestrate mode")

    # Must not raise: a failed switch is user-facing feedback, not
    # a crash of the interactive loop.
    session._apply_state(CommandResult(handled=True, state=CommandState(model="model-b")))

    assert "not supported in --orchestrate mode" in capsys.readouterr().err


def test_apply_state_does_nothing_without_a_model_key():

    session, agent = build_session()

    session._apply_state(CommandResult(handled=True))

    assert agent.switch_calls == []


def _fake_create_provider(models):
    """A create_provider stand-in building a stub client that reports
    ``models`` and carries whatever model its settings asked for."""

    def create(name, settings):
        return SimpleNamespace(
            provider_name=name,
            model=settings.model,
            config=settings,
            models=list(models),
        )

    return create


def _capture_saved_settings(monkeypatch) -> list[tuple[str, str]]:
    saved: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "mcpeanut.cli.interactive_shell.session.set_user_setting",
        lambda key, value: saved.append((key, value)),
    )
    return saved


def test_provider_switch_keeps_the_current_model_when_available(monkeypatch):

    monkeypatch.setattr(
        "mcpeanut.cli.interactive_shell.session.create_provider",
        _fake_create_provider(["model-a", "model-x"]),
    )
    session, agent = build_session()

    session._apply_state(
        CommandResult(
            handled=True, state=CommandState(provider="llama.cpp")
        )
    )

    assert agent.switch_calls == ["model-a"]
    assert agent.model == "model-a"


def test_provider_switch_falls_back_to_the_first_model(monkeypatch):
    """No model requested and the current one isn't offered by the
    new provider: land on its first reported model rather than a
    name it cannot serve."""

    monkeypatch.setattr(
        "mcpeanut.cli.interactive_shell.session.create_provider",
        _fake_create_provider(["model-x", "model-y"]),
    )
    session, agent = build_session()

    session._apply_state(
        CommandResult(
            handled=True, state=CommandState(provider="llama.cpp")
        )
    )

    assert agent.switch_calls == ["model-x"]
    assert agent.model == "model-x"


def test_provider_switch_aborts_on_an_unknown_explicit_model(monkeypatch):
    """An explicitly requested model the new provider doesn't offer
    aborts the switch entirely — the old provider stays in place."""

    monkeypatch.setattr(
        "mcpeanut.cli.interactive_shell.session.create_provider",
        _fake_create_provider(["model-x"]),
    )
    session, agent = build_session()

    session._apply_state(
        CommandResult(
            handled=True,
            state=CommandState(provider="llama.cpp", provider_model="nope"),
        )
    )

    assert agent.switch_calls == []
    assert agent.model == "model-a"


def test_provider_switch_with_save_persists_provider_and_model(monkeypatch):

    monkeypatch.setattr(
        "mcpeanut.cli.interactive_shell.session.create_provider",
        _fake_create_provider(["model-x"]),
    )
    saved = _capture_saved_settings(monkeypatch)
    session, agent = build_session()

    session._apply_state(
        CommandResult(
            handled=True,
            state=CommandState(
                provider="llama.cpp", provider_model="model-x", persist=True
            ),
        )
    )

    assert agent.model == "model-x"
    assert saved == [("llm.provider", "llama.cpp"), ("llm.model", "model-x")]


def test_model_switch_with_save_persists_only_the_model(monkeypatch):

    saved = _capture_saved_settings(monkeypatch)
    session, agent = build_session()

    session._apply_state(
        CommandResult(
            handled=True, state=CommandState(model="model-z", persist=True)
        )
    )

    assert agent.model == "model-z"
    assert saved == [("llm.model", "model-z")]


def test_model_switch_without_save_persists_nothing(monkeypatch):

    saved = _capture_saved_settings(monkeypatch)
    session, agent = build_session()

    session._apply_state(
        CommandResult(handled=True, state=CommandState(model="model-z"))
    )

    assert agent.model == "model-z"
    assert saved == []


class _SnapshotHandler:
    """A CommandHandler stand-in carrying construction-time snapshots,
    like the real one: provider/tools captured once, never refreshed
    on its own."""

    def __init__(self):
        self.provider = "stale-provider"
        self.tools = "stale-tools"

    def handle(self, prompt, last_answer, *, context_length, max_output_tokens, turn_history=None):
        return CommandResult(handled=False, pass_to_agent=True)


def _session_with_snapshot_handler():
    agent = FakeAgentRunner()
    handler = _SnapshotHandler()
    session = InteractiveSession(
        agent=agent, commands=handler, columns=80, show_banner=False
    )
    return session, agent, handler


def test_reload_repoints_the_handler_at_the_live_tools():
    """/reload regression: the runner loaded the new tools, but
    /tools kept showing the startup snapshot (none) because the
    handler was never updated."""

    session, agent, handler = _session_with_snapshot_handler()
    live_tools = object()
    agent.tools = live_tools

    session._apply_state(
        CommandResult(
            handled=True, state=CommandState(server_configs=["fake-config"])
        )
    )

    assert handler.tools is live_tools


def test_model_switch_repoints_the_handler_at_the_live_provider():
    """After /model, the handler's snapshot provider still names the
    old model: /model validation and listings would consult it."""

    session, agent, handler = _session_with_snapshot_handler()

    session._apply_state(
        CommandResult(handled=True, state=CommandState(model="model-b"))
    )

    assert handler.provider is agent.provider


def test_provider_switch_updates_internal_state_for_system_info_tools(
    monkeypatch,
):
    """system_info.get_config/info must report the session's current
    provider/model, not the startup ones: the session keeps the
    shared InternalState current on switches."""

    monkeypatch.setattr(
        "mcpeanut.cli.interactive_shell.session.create_provider",
        _fake_create_provider(["model-x"]),
    )
    session, agent = build_session()
    state = InternalState(provider="ollama", model="model-a")
    agent.internal_state = state

    session._apply_state(
        CommandResult(
            handled=True,
            state=CommandState(provider="llama.cpp", provider_model="model-x"),
        )
    )

    assert state.provider == "llama.cpp"
    assert state.model == "model-x"


def test_apply_state_reloads_servers_when_server_configs_set():
    """/reload's command function loads the configs and hands them
    to this method via the typed `state.server_configs` field, which
    swaps them onto the live MCPServerManager."""

    session, agent = build_session()
    configs = ["fake-config-a", "fake-config-b"]

    session._apply_state(CommandResult(handled=True, state=CommandState(server_configs=configs)))

    assert agent.mcp.load_calls == [configs]


def test_apply_state_reports_a_failed_reload_without_raising(capsys):

    session, agent = build_session()
    agent.mcp.raise_on_load = ValueError("duplicate server name")

    session._apply_state(
        CommandResult(handled=True, state=CommandState(server_configs=["fake-config"]))
    )

    assert "duplicate server name" in capsys.readouterr().err


def test_apply_state_does_nothing_without_server_configs():

    session, agent = build_session()

    session._apply_state(CommandResult(handled=True))

    assert agent.mcp.load_calls == []


def test_render_message_is_never_silently_dropped(capsys):
    """The bug this locks in: any non-break_loop CommandResult with
    a message (unknown command, invalid syntax, /feedback's own
    outcome, ...) was previously never shown to the user at all —
    only break_loop results printed anything."""

    session, _ = build_session()

    session._render_message(
        CommandResult(handled=True, message=["Feedback submitted with rating: 5"])
    )

    assert "Feedback submitted with rating: 5" in capsys.readouterr().err


def test_render_message_prints_every_line_not_just_the_first(capsys):
    """A multi-line message (e.g. a usage hint after an error) was
    previously truncated to message[0] even on the one path
    (break_loop) that printed anything at all."""

    session, _ = build_session()

    session._render_message(
        CommandResult(
            handled=True,
            error=ValueError("bad args"),
            message=["Missing required parameter <model>.", "Usage: /model <model>"],
        )
    )

    captured = capsys.readouterr().err
    assert "Missing required parameter <model>." in captured
    assert "Usage: /model <model>" in captured


def test_render_message_uses_error_styling_when_error_is_set(capsys):

    session, _ = build_session()

    session._render_message(
        CommandResult(handled=True, error=ValueError("x"), message=["Unknown command: /x"])
    )

    # output.error prints "✗ ..."; output.success/.status do not.
    assert "✗" in capsys.readouterr().err


def test_render_message_on_break_loop_with_no_message_still_says_something(capsys):

    session, _ = build_session()

    session._render_message(CommandResult(handled=True, break_loop=True))

    assert "Exiting interactive mode." in capsys.readouterr().err


def run_one_turn(session: InteractiveSession, monkeypatch, prompt: str):
    """Drive InteractiveSession.run() through exactly one prompt,
    then end the loop via EOF, the same way a real terminal session
    ends on Ctrl-D."""

    inputs = iter([prompt])

    def fake_input(_prompt):
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr("builtins.input", fake_input)
    session.run()


def test_plain_prompts_are_routed_to_the_orchestrator(monkeypatch):
    """Regression lock: the session passed `not result.pass_to_agent`
    as `use_orchestrator`, so ordinary prompts (pass_to_agent=True)
    skipped orchestration and handled commands requested it."""

    agent = FakeAgentRunner()
    session = InteractiveSession(
        agent=agent, commands=FakeCommandHandler(), columns=80, show_banner=False
    )

    run_one_turn(session, monkeypatch, "summarize the repository")

    assert agent.last_use_orchestrator is True


def test_handled_commands_do_not_reach_the_runner(monkeypatch):
    """A command result that is handled and not passed to the agent
    must not be routed through the orchestrator either."""

    class HandledCommandHandler:
        def handle(self, *args, **kwargs):
            return CommandResult(handled=True, message=["done"])

    agent = FakeAgentRunner()
    session = InteractiveSession(
        agent=agent, commands=HandledCommandHandler(), columns=80, show_banner=False
    )

    run_one_turn(session, monkeypatch, "/help")

    assert not hasattr(agent, "last_use_orchestrator")


def test_a_failed_agent_run_is_logged_not_just_shown(monkeypatch, caplog, capsys):
    """Regression lock: this failure path previously had no logging
    call at all, so the only trace of an runner-run failure in
    interactive mode was the short message printed to the user —
    the full traceback was never written anywhere."""

    agent = FakeAgentRunner()
    agent.raise_on_run = RuntimeError("backend exploded")

    session = InteractiveSession(
        agent=agent, commands=FakeCommandHandler(), columns=80, show_banner=False
    )

    with caplog.at_level(logging.ERROR):
        run_one_turn(session, monkeypatch, "do the thing")

    assert any(
        getattr(record, "event", None) == "interactive_agent_run_failed"
        for record in caplog.records
    )
    assert "backend exploded" in capsys.readouterr().err


def test_a_failed_command_handling_call_is_logged_with_context(monkeypatch, caplog):
    """The prior version passed the exception object itself as the
    log message with a redundant exc_info=True; this checks the
    replacement actually carries useful structured context."""

    class ExplodingCommandHandler:
        def handle(self, *args, **kwargs):
            raise RuntimeError("command dispatch exploded")

    session = InteractiveSession(
        agent=FakeAgentRunner(),
        commands=ExplodingCommandHandler(),
        columns=80,
        show_banner=False,
    )

    with caplog.at_level(logging.ERROR):
        run_one_turn(session, monkeypatch, "/whatever")

    matching = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "command_handling_failed"
    ]
    assert matching
    assert matching[0].prompt == "/whatever"


class FakePromptSource:
    """A prompt_source stand-in: yields prompts from a fixed queue,
    then None, matching what a real source (terminal or NtfyIO)
    returns to end the session."""

    def __init__(self, prompts: list[str]):
        self._prompts = iter(prompts)

    def next_prompt(self) -> str | None:
        return next(self._prompts, None)


def test_a_custom_prompt_source_is_used_instead_of_the_terminal(monkeypatch):
    """This is the whole point of the prompt_source seam: a caller
    like NtfyIO can stand in for stdin without InteractiveSession
    knowing or caring."""

    def fail_on_input(_prompt):
        raise AssertionError("built-in input() should not be called")

    monkeypatch.setattr("builtins.input", fail_on_input)

    session = InteractiveSession(
        agent=FakeAgentRunner(),
        commands=FakeCommandHandler(),
        columns=80,
        show_banner=False,
        prompt_source=FakePromptSource(["hi there"]),
    )

    session.run()

    assert session.last_answer == "answer to: hi there"


def test_response_sink_receives_the_agents_answer():
    """A response_sink is the only feedback a caller with no
    terminal of their own gets — it must see the same answer that
    gets printed."""

    published: list[str] = []

    session = InteractiveSession(
        agent=FakeAgentRunner(),
        commands=FakeCommandHandler(),
        columns=80,
        show_banner=False,
        prompt_source=FakePromptSource(["hi there"]),
        response_sink=published.append,
    )

    session.run()

    assert published == ["answer to: hi there"]


def test_response_sink_receives_agent_run_errors():

    agent = FakeAgentRunner()
    agent.raise_on_run = RuntimeError("backend exploded")

    published: list[str] = []

    session = InteractiveSession(
        agent=agent,
        commands=FakeCommandHandler(),
        columns=80,
        show_banner=False,
        prompt_source=FakePromptSource(["do the thing"]),
        response_sink=published.append,
    )

    session.run()

    assert published == ["Error: backend exploded"]


def test_response_sink_receives_command_messages():
    """Without this, a command's own message (an unknown-command
    hint, a /feedback confirmation, ...) would print to stderr and
    never reach a caller with no terminal, like an ntfy topic."""

    class UnknownCommandHandler:
        def handle(self, *args, **kwargs):
            return CommandResult(
                handled=True,
                error=ValueError("nope"),
                message=["Unknown command: /bogus"],
            )

    published: list[str] = []

    session = InteractiveSession(
        agent=FakeAgentRunner(),
        commands=UnknownCommandHandler(),
        columns=80,
        show_banner=False,
        prompt_source=FakePromptSource(["/bogus"]),
        response_sink=published.append,
    )

    session.run()

    assert published == ["Unknown command: /bogus"]


def test_stop_token_prompt_never_reaches_the_runner():
    """A "!stop" push is a control instruction, not a prompt: it must
    be swallowed before the command handler / runner ever sees it, or
    the ntfy remote-stop watcher and the main loop would race to
    treat it as a real request."""

    agent = FakeAgentRunner()

    session = InteractiveSession(
        agent=agent,
        commands=FakeCommandHandler(),
        columns=80,
        show_banner=False,
        prompt_source=FakePromptSource([STOP_TOKEN]),
    )

    session.run()

    assert session.last_answer is None
    assert not hasattr(agent, "run_calls") or agent.run_calls == []


def test_stop_token_is_acknowledged_on_the_response_sink():
    """A caller with no terminal (an ntfy topic on a phone) needs the
    ack pushed back, the same way a terminal user gets the printed
    "Stopped the current request." line."""

    published: list[str] = []

    session = InteractiveSession(
        agent=FakeAgentRunner(),
        commands=FakeCommandHandler(),
        columns=80,
        show_banner=False,
        prompt_source=FakePromptSource([STOP_TOKEN]),
        response_sink=published.append,
    )

    session.run()

    assert published == ["Stopped the current request."]


def test_a_stopped_run_publishes_its_partial_answer(capsys):
    """An orchestrated run reports steps completed before the stop;
    that partial answer must be shown and pushed, not swallowed by
    the "Stopped" message."""

    agent = FakeAgentRunner()
    agent.raise_on_run = StopRequested(
        partial_answer="Partially completed before the stop:\n- Step '1' succeeded"
    )

    published: list[str] = []

    session = InteractiveSession(
        agent=agent,
        commands=FakeCommandHandler(),
        columns=80,
        show_banner=False,
        prompt_source=FakePromptSource(["do the thing"]),
        response_sink=published.append,
    )

    session.run()

    captured = capsys.readouterr()

    assert "Stopped the current request." in captured.err
    assert "succeeded" in captured.out
    assert any(
        "Partially completed before the stop" in item
        for item in published
    )


def test_the_prompt_source_clears_a_line_containing_escape(monkeypatch):
    """Pressing (or pasting) Escape while composing a prompt means
    "clear the line and start fresh" — the whole line is discarded
    rather than fed to the agent."""

    from mcpeanut.cli.interactive_shell.session import TerminalPromptSource

    prompt_order = iter(["\x1bhello", "real prompt"])

    monkeypatch.setattr(
        "builtins.input", lambda _prompt: next(prompt_order)
    )
    monkeypatch.setattr("builtins.print", lambda *a, **k: None)

    source = TerminalPromptSource()

    assert source.next_prompt() == ""
    assert source.next_prompt() == "real prompt"
