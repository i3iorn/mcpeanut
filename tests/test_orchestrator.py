from __future__ import annotations

import json

from peanut_core.messages import NeutralToolCall
from peanut_core.stop import StopRequest
from peanut_tools import ToolDefinition, ToolRegistry
from mcpeanut.config import OrchestrationConfig
from peanut_mcp import MCPToolResult
from mcpeanut.orchestration import Orchestrator

from fakes import (
    FakeMCP,
    FakeMessage,
    FakeProvider,
    StopOnReplyProvider,
    text_result,
    tool_def,
)


def build_orchestrator(
    *,
    tools=("search",),
    tool_defs=None,
    config=None,
    training_examples_path=None,
    tool_policy=None,
):
    """An Orchestrator with all three stage clients swapped for fakes.

    Orchestrator constructs its stage clients from --provider in
    __init__, so a live Ollama isn't needed to exercise the plan
    -> match -> execute -> synthesize pipeline; fakes are wired in
    afterwards and the internal Planner/ToolMatcher objects are
    repointed at them to match.

    Pass `tool_defs` (a list of ToolDefinition) instead of `tools`
    when a test needs a non-trivial input_schema; `tools` stays the
    simple case for tests that only care about the tool's name.
    """

    tool_defs = tool_defs if tool_defs is not None else [tool_def(name) for name in tools]
    names = [t.name for t in tool_defs]

    registry = ToolRegistry(tool_defs)
    mcp = FakeMCP(
        results={name: text_result(f"{name} ran") for name in names}
    )

    orchestrator = Orchestrator(
        default_model="m",
        mcp=mcp,
        tools=registry,
        config=config or OrchestrationConfig(),
        training_examples_path=training_examples_path,
        tool_policy=tool_policy,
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


def test_direct_resolution_shortcuts_single_tool_prompt():
    """When the prompt names exactly one tool and quotes its required
    argument, the direct resolver fires and the planner/tool-matcher
    stages are never consulted."""
    from peanut_tools import ToolDefinition

    tool_defs = [
        ToolDefinition(
            name="search",
            description="search the web",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
    ]
    orchestrator, mcp = build_orchestrator(tool_defs=tool_defs)
    # planner & tool_matcher NOT wired with FakeProvider —
    # if either is called the test will fail (no queued responses).
    orchestrator.synthesizer_client = FakeProvider(
        [FakeMessage(content="direct answer")]
    )

    result = orchestrator.run('search with query "hello world"')

    assert result.success
    assert result.answer == "direct answer"
    assert mcp.calls == [("search", {"query": "hello world"})]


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

    # The correction must be a tool message answering the exact
    # call that was invalid, not a bare user message — an
    # assistant turn with tool_calls needs an answering tool
    # message for any provider that enforces that pairing.
    second_call_messages = orchestrator.tool_matcher_client.calls[1].messages
    correction = second_call_messages[-1]
    assert correction["role"] == "tool"
    assert correction["tool_call_id"] == "call_0_a"
    assert "invalid" in correction["content"]


def test_invalid_tool_call_correction_restates_the_schema():
    """The correction should remind the model of the tool's schema,
    not just describe the violation — cheap insurance against a
    model that's lost track of the schema partway through retries."""

    search_def = ToolDefinition(
        name="search",
        description="Find things.",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )

    orchestrator, mcp = build_orchestrator(tool_defs=[search_def])

    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=one_step_plan())]
    )
    orchestrator.planner.provider = orchestrator.planner_client

    missing_required = NeutralToolCall(id="call_0_a", name="search", arguments={})
    good_call = NeutralToolCall(
        id="call_1_b", name="search", arguments={"query": "x"}
    )

    orchestrator.tool_matcher_client = FakeProvider(
        [
            FakeMessage(tool_calls=(missing_required,)),
            FakeMessage(tool_calls=(good_call,)),
        ]
    )
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client

    orchestrator.synthesizer_client = FakeProvider(
        [FakeMessage(content="final answer")]
    )

    result = orchestrator.run("do the thing")

    assert result.success

    correction = orchestrator.tool_matcher_client.calls[1].messages[-1]
    assert "query" in correction["content"]
    assert json.dumps(search_def.input_schema) in correction["content"]


def test_no_tool_call_correction_names_the_available_tools():
    """The generic "call a tool" nudge should name the tools, not
    make the model recall them from the native schema alone."""

    orchestrator, mcp = build_orchestrator(tools=("search", "lookup"))

    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=one_step_plan())]
    )
    orchestrator.planner.provider = orchestrator.planner_client

    good_call = NeutralToolCall(id="call_0_a", name="search", arguments={})

    orchestrator.tool_matcher_client = FakeProvider(
        [
            FakeMessage(content="I don't think I need a tool for this."),
            FakeMessage(tool_calls=(good_call,)),
        ]
    )
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client

    orchestrator.synthesizer_client = FakeProvider(
        [FakeMessage(content="final answer")]
    )

    result = orchestrator.run("do the thing")

    assert result.success

    nudge = orchestrator.tool_matcher_client.calls[1].messages[-1]
    assert nudge["role"] == "user"
    assert "search" in nudge["content"]
    assert "lookup" in nudge["content"]


def test_a_provider_failure_during_tool_matching_is_retried_not_fatal():
    """A dropped connection during tool-matching used to propagate
    straight out of run(), crashing the whole orchestrated request
    instead of being retried like every other failure mode here."""

    orchestrator, mcp = build_orchestrator()

    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=one_step_plan())]
    )
    orchestrator.planner.provider = orchestrator.planner_client

    good_call = NeutralToolCall(id="call_0_a", name="search", arguments={})
    orchestrator.tool_matcher_client = FakeProvider(
        [RuntimeError("connection reset"), FakeMessage(tool_calls=(good_call,))]
    )
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client

    orchestrator.synthesizer_client = FakeProvider(
        [FakeMessage(content="final answer")]
    )

    result = orchestrator.run("do the thing")

    assert result.success
    assert result.answer == "final answer"
    assert len(orchestrator.tool_matcher_client.calls) == 2


def test_a_provider_failure_during_planning_is_retried():

    orchestrator, mcp = build_orchestrator()

    orchestrator.planner_client = FakeProvider(
        [RuntimeError("timed out"), FakeMessage(content=one_step_plan())]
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
    assert len(orchestrator.planner_client.calls) == 2


def test_a_provider_failure_during_synthesis_falls_back_to_step_summaries():
    """Every step already succeeded by the time synthesis runs;
    losing that because the write-up call failed would report a
    working run as a crash instead of falling back like an empty
    synthesizer reply already does."""

    orchestrator, mcp = build_orchestrator()

    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=one_step_plan("do the thing"))]
    )
    orchestrator.planner.provider = orchestrator.planner_client

    call = NeutralToolCall(id="call_0_a", name="search", arguments={})
    orchestrator.tool_matcher_client = FakeProvider(
        [FakeMessage(tool_calls=(call,))]
    )
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client

    orchestrator.synthesizer_client = FakeProvider([RuntimeError("backend down")])

    result = orchestrator.run("do the thing")

    assert result.success
    assert "search ran" in result.answer


def test_session_context_reaches_the_planners_first_message():
    """The orchestrator itself has no persistent conversation state
    (a fresh RunContext is built every run()); session_context is
    the caller's only way to give the planner memory of earlier
    turns in the same interactive session."""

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

    orchestrator.run(
        "and its population?",
        session_context="Earlier in this conversation:\n"
        "User: what is the capital of France\n"
        "Assistant: Paris",
    )

    # String session context arrives as its own delimited history
    # message; the current request is the last message, verbatim —
    # the two are never blended into one string again.
    planner_messages = orchestrator.planner_client.calls[0].messages
    planner_prompt = "\n".join(m["content"] for m in planner_messages)

    assert "what is the capital of France" in planner_prompt
    assert "<session_history>" in planner_messages[0]["content"]
    assert planner_messages[-1]["content"] == "and its population?"


def test_replan_context_includes_completed_steps_and_full_attempt_history():
    """Replanning used to see only the failed step's last error.
    It should also see everything that already succeeded, and every
    attempt that failed differently along the way."""

    orchestrator, mcp = build_orchestrator(
        tools=("fetch", "send"),
        config=OrchestrationConfig(max_step_retries=1),
    )

    two_step_plan = json.dumps(
        {
            "steps": [
                {"id": "a", "description": "fetch the data", "depends_on": []},
                {"id": "b", "description": "send the result", "depends_on": ["a"]},
            ]
        }
    )
    revised_plan = json.dumps(
        {"steps": [{"id": "c", "description": "retry sending", "depends_on": []}]}
    )

    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=two_step_plan), FakeMessage(content=revised_plan)]
    )
    orchestrator.planner.provider = orchestrator.planner_client

    fetch_call = NeutralToolCall(id="call_fetch", name="fetch", arguments={})

    bad_send = NeutralToolCall(
        id="call_send_1", name="send", arguments={"unexpected": "x"}
    )
    failing_send = NeutralToolCall(id="call_send_2", name="send", arguments={})
    retry_call = NeutralToolCall(id="call_retry", name="fetch", arguments={})

    orchestrator.tool_matcher_client = FakeProvider(
        [
            FakeMessage(tool_calls=(fetch_call,)),
            FakeMessage(tool_calls=(bad_send,)),
            FakeMessage(tool_calls=(failing_send,)),
            FakeMessage(tool_calls=(retry_call,)),
        ]
    )
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client

    orchestrator.synthesizer_client = FakeProvider(
        [FakeMessage(content="final answer")]
    )

    mcp.results["send"] = MCPToolResult.error("SMTP connection refused")

    result = orchestrator.run("fetch and send")

    assert result.success

    replan_prompt = orchestrator.planner_client.calls[1].messages[-1]["content"]

    # The successful "fetch" step's output must be visible so the
    # replanned steps can build on it instead of redoing it blind.
    assert "fetch ran" in replan_prompt

    # Both distinct failure modes for the "send" step must appear,
    # not just the last one.
    assert "Unexpected argument" in replan_prompt
    assert "SMTP connection refused" in replan_prompt


def test_run_resets_tool_failure_memory_between_calls():
    """One Orchestrator instance serves every prompt in an
    interactive session; a tool failure in the first prompt must
    not permanently block retrying the same call in a later,
    unrelated prompt (integration-level companion to the direct
    ToolExecutor test in test_tool_executor.py)."""

    orchestrator, mcp = build_orchestrator(
        tools=("flaky",),
        config=OrchestrationConfig(max_step_retries=0, max_replans=0),
    )
    mcp.raises["flaky"] = RuntimeError("connection reset")

    call = NeutralToolCall(id="call_0", name="flaky", arguments={})

    orchestrator.planner_client = FakeProvider([FakeMessage(content=one_step_plan())])
    orchestrator.planner.provider = orchestrator.planner_client
    orchestrator.tool_matcher_client = FakeProvider([FakeMessage(tool_calls=(call,))])
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client
    orchestrator.synthesizer_client = FakeProvider([])  # unreached: run fails first

    first = orchestrator.run("do the flaky thing")
    assert not first.success

    # Simulate the flakiness having cleared, as a real backend would.
    del mcp.raises["flaky"]

    orchestrator.planner_client = FakeProvider([FakeMessage(content=one_step_plan())])
    orchestrator.planner.provider = orchestrator.planner_client
    orchestrator.tool_matcher_client = FakeProvider([FakeMessage(tool_calls=(call,))])
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client
    orchestrator.synthesizer_client = FakeProvider(
        [FakeMessage(content="second run answer")]
    )

    second = orchestrator.run("do the flaky thing again")

    assert second.success
    assert second.answer == "second run answer"

    # Two calls must have reached the MCP server: the failed first
    # attempt and the successful second-run attempt. If failure
    # memory had leaked across runs, the second would have been
    # short-circuited before ever reaching mcp.call_tool, and this
    # would be 1.
    assert len(mcp.calls) == 2


def test_a_revised_plan_reusing_a_step_id_does_not_clobber_the_original():
    """Planner-chosen step ids are short and not namespaced across
    plan attempts, so a revised plan is free to reuse an id an
    earlier, abandoned plan already used. The run's own audit trail
    (OrchestrationResult.step_results) must not silently lose the
    earlier attempt's result because of that, and synthesis must
    resolve the *current* plan's step, not the old one."""

    orchestrator, mcp = build_orchestrator(
        tools=("fetch", "flaky"),
        config=OrchestrationConfig(max_step_retries=0),
    )

    plan_one = json.dumps(
        {
            "steps": [
                {"id": "1", "description": "old task", "depends_on": []},
                {"id": "2", "description": "flaky task", "depends_on": ["1"]},
            ]
        }
    )
    # Reuses id "1" for an unrelated step.
    plan_two = json.dumps(
        {"steps": [{"id": "1", "description": "new task", "depends_on": []}]}
    )

    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=plan_one), FakeMessage(content=plan_two)]
    )
    orchestrator.planner.provider = orchestrator.planner_client

    old_fetch = NeutralToolCall(id="call_old", name="fetch", arguments={})
    flaky_call = NeutralToolCall(id="call_flaky", name="flaky", arguments={})
    new_fetch = NeutralToolCall(id="call_new", name="fetch", arguments={})

    orchestrator.tool_matcher_client = FakeProvider(
        [
            FakeMessage(tool_calls=(old_fetch,)),
            FakeMessage(tool_calls=(flaky_call,)),
            FakeMessage(tool_calls=(new_fetch,)),
        ]
    )
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client

    orchestrator.synthesizer_client = FakeProvider(
        [FakeMessage(content="final answer")]
    )

    mcp.results["flaky"] = MCPToolResult.error("flaky tool broke")

    result = orchestrator.run(
        "do old and flaky things, then recover",
    )

    assert result.success

    # Both generation 0's successful "1" (old task) and generation
    # 1's successful "1" (new task) must survive in the audit trail
    # — the bug would have the second silently overwrite the first,
    # leaving only 2 entries total instead of 3.
    descriptions = sorted(r.step.description for r in result.step_results)
    assert descriptions == ["flaky task", "new task", "old task"]

    successful_new_task = [
        r
        for r in result.step_results
        if r.step.description == "new task"
    ]
    assert len(successful_new_task) == 1
    assert successful_new_task[0].success

    # Synthesis must resolve the *current* plan's step "1" (new
    # task), not the abandoned plan's step "1" (old task).
    synthesis_prompt = orchestrator.synthesizer_client.calls[0].messages[-1][
        "content"
    ]
    assert "new task" in synthesis_prompt
    assert "old task" not in synthesis_prompt


def test_training_examples_are_written_through_the_real_call_site(tmp_path):
    """This flag was previously wired to a writer whose record()
    signature didn't match how Orchestrator actually calls it, so
    turning it on would have raised a TypeError on the first tool
    match of any run."""

    examples_path = tmp_path / "examples.jsonl"

    orchestrator, mcp = build_orchestrator(training_examples_path=examples_path)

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

    lines = examples_path.read_text().splitlines()
    assert len(lines) == 1

    example = json.loads(lines[0])
    assert example["step"] == "do the thing"

    assistant_turn = next(
        m for m in example["messages"] if m["role"] == "assistant"
    )
    assert assistant_turn["tool_calls"][0]["function"]["name"] == "search"


def test_every_stage_is_told_the_current_date(monkeypatch):
    """Regression lock: only the plain runner loop injected the
    current date. None of the three orchestration stages knew what
    day it was, so the same date-relative prompt ("this week",
    "how many days until ...") answered correctly in one mode and
    from the model's training cutoff in the other."""

    import datetime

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

    today = datetime.date.today().isoformat()

    for provider in (
        orchestrator.planner_client,
        orchestrator.tool_matcher_client,
        orchestrator.synthesizer_client,
    ):
        assert provider.calls, "expected at least one chat() call"
        for record in provider.calls:
            assert today in (record.system or ""), (
                "a stage was not told the current date"
            )


def test_the_tool_matcher_sees_the_users_original_request():
    """Regression lock: the matcher only ever saw the planner's
    paraphrase of a step ("Step: ..."), yet it is the stage that
    picks the concrete tool arguments. Anything the planner
    compressed away — an exact filename, path, or value — was
    unrecoverable at exactly the moment it mattered."""

    orchestrator, _ = build_orchestrator()

    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=one_step_plan("look at the file"))]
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

    prompt = "read /etc/hosts.backup.2019 and tell me the second line"
    orchestrator.run(prompt)

    matcher_prompt = orchestrator.tool_matcher_client.calls[0].messages[0]["content"]

    assert prompt in matcher_prompt
    # The step must still be the instruction, not the whole request:
    # sources are delimited blocks, step last.
    assert f"<overall_user_request>\n{prompt}\n</overall_user_request>" in matcher_prompt
    assert "<current_step>\nlook at the file\n</current_step>" in matcher_prompt


def test_the_step_stays_the_last_thing_the_matcher_reads():
    """Ordering matters: background first, the step it must
    actually satisfy last."""

    from mcpeanut.orchestration.models import PlanStep
    from mcpeanut.orchestration.tool_matcher import ToolMatcher

    messages = ToolMatcher(provider=None).initial_messages(
        PlanStep(step_id="1", description="do the step", depends_on=()),
        context_text="Context from prior steps:\n- Step '0': done",
        user_request="the original request",
    )

    content = messages[0]["content"]

    assert content.index("the original request") < content.index("prior steps")
    assert content.index("prior steps") < content.index("<current_step>")
    assert content.rstrip().endswith("</current_step>")


# ======================================================================
# Cooperative stop / cancellation
# ======================================================================


def test_pre_requested_stop_prevents_planning():
    """A stop that lands before the run starts must be honored at
    the first checkpoint, before any stage provider is ever called —
    and must come back as a `stopped` result, not an exception."""

    orchestrator, _ = build_orchestrator()

    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=one_step_plan())]
    )
    orchestrator.planner.provider = orchestrator.planner_client

    stop = StopRequest()
    stop.request_stop()

    result = orchestrator.run("do the thing", stop=stop)

    assert result.stopped
    assert result.step_results == ()
    assert not result.answer
    assert orchestrator.planner_client.calls == []


def test_stop_during_step_execution_prevents_synthesis():
    """Escape pressed while a step is executing should not cancel
    the step that's already running; it stops the pipeline before
    the synthesizer is called and returns a partial answer with the
    steps that already completed."""

    orchestrator, mcp = build_orchestrator()

    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=one_step_plan())]
    )
    orchestrator.planner.provider = orchestrator.planner_client

    call = NeutralToolCall(id="call_0_a", name="search", arguments={})

    stop = StopRequest()

    orchestrator.tool_matcher_client = StopOnReplyProvider(
        stop,
        [FakeMessage(tool_calls=(call,))],
    )
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client

    orchestrator.synthesizer_client = FakeProvider(
        [FakeMessage(content="final answer")]
    )

    result = orchestrator.run("do the thing", stop=stop)

    # The tool call that was already in flight completed...
    assert mcp.calls == [("search", {})]
    # ...but synthesis never happened.
    assert orchestrator.synthesizer_client.calls == []

    # The completed step is reported back rather than discarded.
    assert result.stopped
    assert "search ran" in result.answer
    assert len(result.step_results) == 1


def test_identical_stage_settings_share_one_provider_client(monkeypatch):
    """Startup regression: with llama.cpp, the agent plus three
    identically-configured stage clients loaded the GGUF four times
    (four rounds of kv-cache stderr noise). Stages resolving to the
    same provider/model/limits must share one client; a stage with
    its own model still gets its own."""

    from types import SimpleNamespace

    created = []

    def fake_create(provider, settings):
        created.append((provider, settings.model))
        return SimpleNamespace(provider_name=provider, model=settings.model)

    monkeypatch.setattr(
        "mcpeanut.orchestration.stages.create_provider", fake_create
    )

    config = OrchestrationConfig(
        planner_model="", tool_matcher_model="", synthesizer_model=""
    )
    orchestrator = Orchestrator(
        default_model="m",
        mcp=FakeMCP(),
        tools=ToolRegistry(),
        config=config,
        provider="ollama",
        context_length=1024,
        max_output_tokens=512,
    )

    assert created == [("ollama", "m")]
    assert (
        orchestrator.planner.provider
        is orchestrator.tool_matcher.provider
        is orchestrator.synthesizer.provider
    )

    # A stage pinned to its own model breaks the sharing for itself only.
    created.clear()
    config = OrchestrationConfig(
        planner_model="", tool_matcher_model="", synthesizer_model="other"
    )
    orchestrator = Orchestrator(
        default_model="m",
        mcp=FakeMCP(),
        tools=ToolRegistry(),
        config=config,
        provider="ollama",
        context_length=1024,
        max_output_tokens=512,
    )

    assert created == [("ollama", "m"), ("ollama", "other")]
    assert orchestrator.planner.provider is orchestrator.tool_matcher.provider
    assert orchestrator.synthesizer.provider is not orchestrator.planner.provider


def test_switch_stage_models_rebuilds_all_stages_on_the_new_provider(
    monkeypatch,
):
    """Interactive /model and /provider switches repoint the
    orchestrator stages (previously impossible: switching was
    refused in orchestrated mode). Stages keep their resolved
    limits and still share one client when settings match."""

    from types import SimpleNamespace

    created = []

    def fake_create(provider, settings):
        created.append(
            (
                provider,
                settings.model,
                settings.context_length,
                settings.max_output_tokens,
            )
        )
        return SimpleNamespace(provider_name=provider, model=settings.model)

    monkeypatch.setattr(
        "mcpeanut.orchestration.stages.create_provider", fake_create
    )

    config = OrchestrationConfig(
        planner_model="", tool_matcher_model="", synthesizer_model=""
    )
    orchestrator = Orchestrator(
        default_model="m",
        mcp=FakeMCP(),
        tools=ToolRegistry(),
        config=config,
        provider="ollama",
        context_length=1024,
        max_output_tokens=512,
    )
    assert created == [("ollama", "m", 1024, 512)]

    orchestrator.switch_stage_models("llama.cpp", "model.gguf")

    assert created[-1] == ("llama.cpp", "model.gguf", 1024, 512)
    assert (
        orchestrator.planner.provider
        is orchestrator.tool_matcher.provider
        is orchestrator.synthesizer.provider
    )
    assert orchestrator.planner.provider.provider_name == "llama.cpp"
    assert orchestrator.planner.provider.model == "model.gguf"
    assert orchestrator.provider == "llama.cpp"
    # The *_client accessors used across the pipeline see the swap.
    assert orchestrator.planner_client is orchestrator.planner.provider
    assert orchestrator.tool_matcher_client is orchestrator.tool_matcher.provider
    assert orchestrator.synthesizer_client is orchestrator.synthesizer.provider


def test_enabled_verifier_can_reject_answer_and_trigger_replan():
    from dataclasses import replace

    base = OrchestrationConfig(max_replans=1)
    config = replace(
        base,
        roles=tuple(
            replace(role, enabled=True) if role.name == "verifier" else role
            for role in base.roles
        ),
    )
    orchestrator, mcp = build_orchestrator(config=config)
    assert orchestrator.verifier is not None

    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=one_step_plan()), FakeMessage(content=one_step_plan())]
    )
    orchestrator.planner.provider = orchestrator.planner_client
    call = NeutralToolCall(id="call_1", name="search", arguments={})
    orchestrator.tool_matcher_client = FakeProvider(
        [FakeMessage(tool_calls=(call,)), FakeMessage(tool_calls=(call,))]
    )
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client
    orchestrator.synthesizer_client = FakeProvider(
        [FakeMessage(content="first answer"), FakeMessage(content="second answer")]
    )
    orchestrator.synthesizer.provider = orchestrator.synthesizer_client
    orchestrator.verifier.provider = FakeProvider(
        [
            FakeMessage(content='{"verdict": "fail", "reason": "unsupported"}'),
            FakeMessage(content='{"verdict": "pass", "reason": "grounded"}'),
        ]
    )

    result = orchestrator.run("do the thing")

    assert result.success is True
    assert result.answer == "second answer"
    assert result.replans_used == 1
    assert len(orchestrator.verifier.provider.calls) == 2
    assert len(mcp.calls) == 2


def test_same_provider_model_switch_preserves_pinned_stage_models(monkeypatch):
    from types import SimpleNamespace

    created = []

    def fake_create(provider, settings):
        created.append((provider, settings.model))
        return SimpleNamespace(provider_name=provider, model=settings.model)

    monkeypatch.setattr(
        "mcpeanut.orchestration.stages.create_provider", fake_create
    )
    config = OrchestrationConfig(
        planner_model="",
        tool_matcher_model="functiongemma",
        synthesizer_model="",
    )
    orchestrator = Orchestrator(
        default_model="m",
        mcp=FakeMCP(),
        tools=ToolRegistry(),
        config=config,
        provider="ollama",
    )
    orchestrator.switch_stage_models(
        "ollama", "new-model", preserve_configured_models=True
    )

    assert orchestrator.planner.provider.model == "new-model"
    assert orchestrator.tool_matcher.provider.model == "functiongemma"
    assert orchestrator.synthesizer.provider.model == "new-model"


def test_shared_tool_policy_blocks_denied_tool_in_orchestration():
    from mcpeanut.tool_policy import ToolPolicy

    orchestrator, mcp = build_orchestrator(
        config=OrchestrationConfig(max_step_retries=0, max_replans=0),
        tool_policy=ToolPolicy(deny=("search",)),
    )
    orchestrator.planner_client = FakeProvider(
        [FakeMessage(content=one_step_plan())]
    )
    orchestrator.planner.provider = orchestrator.planner_client

    call = NeutralToolCall(id="call_0_a", name="search", arguments={})
    matcher_provider = FakeProvider(
        [FakeMessage(tool_calls=(call,)) for _ in range(6)]
    )
    orchestrator.tool_matcher_client = matcher_provider
    orchestrator.tool_matcher.provider = matcher_provider

    result = orchestrator.run("do the thing")

    assert not result.success
    assert mcp.calls == []
    assert "denied by tools.deny" in result.answer or any(
        "denied by tools.deny" in str(err)
        for step_result in result.step_results
        for attempt in step_result.attempts
        for err in attempt.validation_errors
    )


def test_shared_tool_policy_filters_tools_and_direct_resolution():
    from peanut_tools import ToolDefinition
    from mcpeanut.tool_policy import ToolPolicy

    tool = ToolDefinition(
        name="search",
        description="search the web",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )
    policy = ToolPolicy(deny=("search",))
    assert policy.filter_tools([tool]) == ()
    assert policy.allows("other")
    assert not policy.allows("search")
