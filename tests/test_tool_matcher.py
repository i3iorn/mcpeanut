from __future__ import annotations

from mcpeanut.agent.messages import NeutralToolCall
from mcpeanut.orchestration.models import PlanStep
from mcpeanut.orchestration.tool_matcher import ToolMatcher

from fakes import FakeMessage, FakeProvider, tool_def


def test_extra_tool_calls_are_acknowledged_not_silently_dropped():
    """ToolMatcher wants exactly one tool call per turn, but if a
    model proposes several anyway, every tool_calls entry on that
    assistant turn still needs an answering tool message — leaving
    one dangling breaks any provider that enforces the pairing."""

    first = NeutralToolCall(id="call_0", name="search", arguments={})
    second = NeutralToolCall(id="call_1", name="lookup", arguments={})

    provider = FakeProvider([FakeMessage(tool_calls=(first, second))])
    matcher = ToolMatcher(provider)

    step = PlanStep(step_id="1", description="do the thing")
    messages = matcher.initial_messages(step, context_text="")

    result = matcher.propose(
        step,
        (tool_def("search"), tool_def("lookup")),
        messages,
        attempt=1,
        available_tool_names=["search", "lookup"],
    )

    assert result is first, "only the first call should be returned for execution"

    tool_messages = [m for m in messages if m["role"] == "tool"]

    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_1"
    assert "not executed" in tool_messages[0]["content"]


def test_a_single_tool_call_needs_no_acknowledgment_message():

    call = NeutralToolCall(id="call_0", name="search", arguments={})
    provider = FakeProvider([FakeMessage(tool_calls=(call,))])
    matcher = ToolMatcher(provider)

    step = PlanStep(step_id="1", description="do the thing")
    messages = matcher.initial_messages(step, context_text="")

    matcher.propose(
        step,
        (tool_def("search"),),
        messages,
        attempt=1,
        available_tool_names=["search"],
    )

    assert not [m for m in messages if m["role"] == "tool"]
