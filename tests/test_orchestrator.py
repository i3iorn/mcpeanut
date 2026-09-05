from __future__ import annotations

import json

from mcpeanut.agent.messages import NeutralToolCall
from mcpeanut.agent.tools import ToolRegistry
from mcpeanut.config import OrchestrationConfig
from mcpeanut.orchestration import Orchestrator

from fakes import FakeMCP, FakeMessage, FakeProvider, text_result, tool_def


def build_orchestrator(*, tools=("search",)):
    """An Orchestrator with all three stage clients swapped for fakes.

    Orchestrator constructs its stage clients from --provider in
    __init__, so a live Ollama isn't needed to exercise the plan
    -> match -> execute -> synthesize pipeline; fakes are wired in
    afterwards and the internal Planner/ToolMatcher objects are
    repointed at them to match.
    """

    registry = ToolRegistry([tool_def(name) for name in tools])
    mcp = FakeMCP(
        results={name: text_result(f"{name} ran") for name in tools}
    )

    orchestrator = Orchestrator(
        default_model="m",
        mcp=mcp,
        tools=registry,
        config=OrchestrationConfig(),
    )

    return orchestrator, mcp


def one_step_plan(description: str = "do the thing") -> str:
    return json.dumps(
        {"steps": [{"id": "1", "description": description, "depends_on": []}]}
    )


def test_full_run_plans_matches_executes_and_synthesizes():

    orchestrator, mcp = build_orchestrator()

    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=one_step_plan())]
    )
    orchestrator.planner.provider = orchestrator.planner_client

    call = NeutralToolCall(id="call_0_a", name="search", arguments={})
    orchestrator.tool_matcher_client = FakeProvider(
        [FakeMessage(tool_calls=(call,))]
    )
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client

    orchestrator.synthesizer_client = FakeProvider(
        [FakeMessage(content="final answer")]
    )

    result = orchestrator.run("do the thing")

    assert result.success
    assert result.answer == "final answer"
    assert mcp.calls == [("search", {})]


def test_system_prompt_is_out_of_band_for_every_stage():
    """None of the three stages should leak a system message.

    Each stage has its own prompt, so folding it into the message
    list the way the old code did would mean carrying a stale
    system turn into every retry.
    """

    orchestrator, _ = build_orchestrator()

    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=one_step_plan())]
    )
    orchestrator.planner.provider = orchestrator.planner_client

    call = NeutralToolCall(id="call_0_a", name="search", arguments={})
    orchestrator.tool_matcher_client = FakeProvider(
        [FakeMessage(tool_calls=(call,))]
    )
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client

    orchestrator.synthesizer_client = FakeProvider(
        [FakeMessage(content="final answer")]
    )

    orchestrator.run("do the thing")

    for provider in (
        orchestrator.planner_client,
        orchestrator.tool_matcher_client,
        orchestrator.synthesizer_client,
    ):

        assert provider.calls, "expected at least one chat() call"

        for call_record in provider.calls:

            assert call_record.system, "system prompt missing from chat()"
            assert all(
                message["role"] != "system"
                for message in call_record.messages
            ), "a system-role message leaked into the message list"


def test_matcher_retries_on_an_invalid_tool_call():
    """A validation failure should be reported back, not raised."""

    orchestrator, mcp = build_orchestrator()

    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=one_step_plan())]
    )
    orchestrator.planner.provider = orchestrator.planner_client

    bad_call = NeutralToolCall(
        id="call_0_a", name="search", arguments={"unexpected": "x"}
    )
    good_call = NeutralToolCall(id="call_1_b", name="search", arguments={})

    orchestrator.tool_matcher_client = FakeProvider(
        [
            FakeMessage(tool_calls=(bad_call,)),
            FakeMessage(tool_calls=(good_call,)),
        ]
    )
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client

    orchestrator.synthesizer_client = FakeProvider(
        [FakeMessage(content="final answer")]
    )

    result = orchestrator.run("do the thing")

    assert result.success
    assert mcp.calls == [("search", {})]

    # The matcher's second attempt must have seen the correction
    # nudge, appended as a plain user message via the shared builder.
    second_call_messages = orchestrator.tool_matcher_client.calls[1].messages
    assert "invalid" in second_call_messages[-1]["content"]
