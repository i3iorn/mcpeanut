from __future__ import annotations

import pytest

from mcpeanut.agent.tools import ToolRegistry
from mcpeanut.cli.interactive_shell.agent_runner import AgentRunner

from fakes import FakeMCP, tool_def


def build_runner(*, orchestrator=None) -> AgentRunner:

    registry = ToolRegistry([tool_def("search")])
    mcp = FakeMCP()

    return AgentRunner(
        model="model-a",
        mcp=mcp,
        tools=registry,
        max_iterations=5,
        context_length=1024,
        max_output_tokens=256,
        orchestrator=orchestrator,
        provider="ollama",
    )


def test_switch_model_updates_the_active_model():

    runner = build_runner()

    runner.switch_model("model-b")

    assert runner.model == "model-b"
    assert runner.agent.provider.model == "model-b"


def test_switch_model_preserves_conversation_history():
    """The whole point of switching mid-session rather than
    restarting: the new model answers the next turn of the *same*
    conversation, not a blank one."""

    runner = build_runner()

    runner.agent.conversation.add_user("hello")
    before = runner.agent.conversation.messages

    runner.switch_model("model-b")

    assert runner.agent.conversation.messages == before


def test_switch_model_is_refused_in_orchestrated_mode():
    """A bare model name has no way to say which of the
    orchestrator's three separate models (planner/tool-matcher/
    synthesizer) it means to replace."""

    runner = build_runner(orchestrator=object())

    with pytest.raises(ValueError, match="orchestrate"):
        runner.switch_model("model-b")

    # The refused switch must not have changed anything.
    assert runner.model == "model-a"
