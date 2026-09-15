from __future__ import annotations

from mcpeanut.agent.tools import ToolRegistry
from mcpeanut.cli.interactive_shell.shell import interactive_shell

from fakes import FakeMCP


def build_call_kwargs(**overrides):
    from mcpeanut.agent.tools import ToolExecutor

    mcp = FakeMCP()
    registry = ToolRegistry([])
    executor = ToolExecutor(mcp=mcp, registry=registry)

    kwargs = dict(
        model="model-a",
        mcp=mcp,
        executor=executor,
        tools=registry,
        max_iterations=5,
        context_length=1024,
        max_output_tokens=256,
        columns=80,
        show_banner=False,
        provider="ollama",
    )
    kwargs.update(overrides)
    return kwargs


def test_ntfy_topic_wires_up_ntfyio_as_the_prompt_source_and_response_sink(
    monkeypatch,
):
    """interactive_shell() is the only place NtfyIO gets constructed
    from a bare --ntfy-topic string; this locks in that giving a
    topic actually swaps out the terminal rather than silently
    being ignored."""

    captured = {}

    class FakeSession:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run(self):
            pass

    monkeypatch.setattr(
        "mcpeanut.cli.interactive_shell.shell.InteractiveSession", FakeSession
    )

    interactive_shell(**build_call_kwargs(ntfy_topic="secret-topic-123"))

    assert captured["prompt_source"] is not None
    assert captured["prompt_source"].topic == "secret-topic-123"
    assert captured["response_sink"] == captured["prompt_source"].publish


def test_without_ntfy_topic_the_terminal_is_used(monkeypatch):

    captured = {}

    class FakeSession:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run(self):
            pass

    monkeypatch.setattr(
        "mcpeanut.cli.interactive_shell.shell.InteractiveSession", FakeSession
    )

    interactive_shell(**build_call_kwargs())

    assert captured["prompt_source"] is None
    assert captured["response_sink"] is None
