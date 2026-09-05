from __future__ import annotations

from mcpeanut.cli.interactive_shell.commands import CommandResult
from mcpeanut.cli.interactive_shell.session import InteractiveSession


class FakeAgentRunner:
    """A minimal stand-in for AgentRunner: just enough surface for
    InteractiveSession's own logic, none of the real provider/tool
    plumbing."""

    def __init__(self):
        self.model = "model-a"
        self.switch_calls: list[str] = []
        self.raise_on_switch: Exception | None = None

    def switch_model(self, new_model: str) -> None:
        self.switch_calls.append(new_model)
        if self.raise_on_switch is not None:
            raise self.raise_on_switch
        self.model = new_model


def build_session() -> tuple[InteractiveSession, FakeAgentRunner]:

    agent = FakeAgentRunner()
    session = InteractiveSession(
        agent=agent, commands=None, columns=80, show_banner=False
    )
    return session, agent


def test_apply_state_switches_the_model_on_success(capsys):

    session, agent = build_session()

    session._apply_state(CommandResult(handled=True, state={"model": "model-b"}))

    assert agent.switch_calls == ["model-b"]
    assert agent.model == "model-b"
    assert "Switched to model: model-b" in capsys.readouterr().err


def test_apply_state_reports_a_failed_switch_without_raising(capsys):

    session, agent = build_session()
    agent.raise_on_switch = ValueError("not supported in --orchestrate mode")

    # Must not raise: a failed switch is user-facing feedback, not
    # a crash of the interactive loop.
    session._apply_state(CommandResult(handled=True, state={"model": "model-b"}))

    assert "not supported in --orchestrate mode" in capsys.readouterr().err


def test_apply_state_does_nothing_without_a_model_key():

    session, agent = build_session()

    session._apply_state(CommandResult(handled=True))

    assert agent.switch_calls == []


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
