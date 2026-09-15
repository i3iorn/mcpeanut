from __future__ import annotations

from mcpeanut.cli.interactive_shell.commands._commands import feedback_fn
from mcpeanut.cli.interactive_shell.commands.input import CommandInput


class RecordingSink:
    def __init__(self):
        self.records = []

    def submit(self, record):
        self.records.append(record)


def build_input(**overrides) -> CommandInput:
    from mcpeanut.agent.providers import create_provider
    from mcpeanut.agent.providers.settings import ModelSettings

    defaults = dict(
        prompt="/feedback",
        last_answer="the previous answer",
        provider=create_provider("ollama", ModelSettings(model="model-a", context_length=1024, max_output_tokens=256)),
        tools=None,
        columns=80,
        context_length=1024,
        max_output_tokens=256,
        feedback_sink=RecordingSink(),
        args=[],
        parameters={},
    )
    defaults.update(overrides)
    return CommandInput(**defaults)


def test_feedback_with_no_rating_argument_and_no_terminal_does_not_raise(monkeypatch):
    """Regression lock: without a rating argument, feedback_fn reads
    the rating from input(), which has nothing to answer it when the
    session has no real terminal (e.g. --ntfy-topic) — input() raises
    EOFError immediately. That previously propagated all the way out
    of the command as an uncaught exception instead of a normal,
    user-facing CommandResult."""

    def fail_with_eof(_prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", fail_with_eof)

    result = feedback_fn(build_input())

    assert result.error is None
    assert "No rating provided; feedback cancelled." in result.message


def test_feedback_ctrl_c_while_prompting_for_rating_does_not_raise(monkeypatch):

    def fail_with_interrupt(_prompt):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", fail_with_interrupt)

    result = feedback_fn(build_input())

    assert result.error is None
    assert "No rating provided; feedback cancelled." in result.message


def test_feedback_with_rating_argument_never_reads_the_terminal(monkeypatch):

    def fail_on_input(_prompt):
        raise AssertionError("input() should not be called when a rating was given")

    monkeypatch.setattr("builtins.input", fail_on_input)

    sink = RecordingSink()
    result = feedback_fn(build_input(feedback_sink=sink, parameters={"rating": "5"}))

    assert "Feedback submitted with rating: 5" in result.message
    assert len(sink.records) == 1
