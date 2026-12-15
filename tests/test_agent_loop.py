from __future__ import annotations

import datetime

import pytest

from mcpeanut.agent.agent import Agent
from peanut_core.messages import ASSISTANT_ROLE, TOOL_ROLE, NeutralToolCall
from peanut_core.stop import StopRequest, StopRequested
from peanut_tools import ToolDefinition, ToolRegistry, ToolExecutor
from mcpeanut.agent.config import AgentConfig

from fakes import FakeMCP, FakeMessage, FakeProvider, StopOnReplyProvider, text_result, tool_def


def _loop_tool(name: str) -> ToolDefinition:
    """A permissive test tool so plain-loop tests can use varied args."""

    return ToolDefinition(
        name=name,
        description="A test tool.",
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": True,
        },
    )


def build_agent(
    replies,
    *,
    tools=("search",),
    max_iterations=5,
    results=None,
    **agent_config_kwargs,
):

    provider = FakeProvider(replies)
    registry = ToolRegistry([_loop_tool(name) for name in tools])

    mcp = FakeMCP(
        results=results
        if results is not None
        else {name: text_result(f"{name} ran") for name in tools}
    )

    executor = ToolExecutor(mcp=mcp, registry=registry)

    agent = Agent(
        provider=provider,
        executor=executor,
        config=AgentConfig(
            max_iterations=max_iterations, **agent_config_kwargs
        ),
    )

    return agent, provider, mcp


def test_text_reply_is_returned_stripped():

    agent, provider, _ = build_agent([FakeMessage(content="  hello  ")])

    assert agent.run("hi there") == "hello"
    assert len(provider.calls) == 1


def test_system_prompt_travels_out_of_band():
    """The system prompt is a `system=` argument, not messages[0].

    Providers disagree about where system content goes, so the
    conversation must not bake it into the message list.
    """

    agent, provider, _ = build_agent([FakeMessage(content="done")])

    agent.run("hi there")

    call = provider.calls[0]

    assert call.system
    assert all(
        message["role"] != "system" for message in call.messages
    )


def test_current_date_is_injected_into_the_system_prompt():
    """Models otherwise have no way to know 'today' beyond their
    training cutoff, and every prompt asking for something
    date-relative (deadlines, "this week", relative scheduling)
    depends on it."""

    agent, provider, _ = build_agent([FakeMessage(content="done")])

    agent.run("hi there")

    today = datetime.date.today().isoformat()
    assert f"current_date: {today}" in provider.calls[0].system


def test_current_date_is_not_duplicated_across_runs():
    """Agent instances (and interactive sessions) live across many
    runs; refreshing the date must replace, not accumulate."""

    agent, provider, _ = build_agent(
        [FakeMessage(content="first"), FakeMessage(content="second")]
    )

    agent.run("hi there")
    agent.run("hi again")

    assert provider.calls[-1].system.count("current_date:") == 1


def test_tool_call_result_carries_the_matching_id():

    call = NeutralToolCall(id="call_0_abc", name="search", arguments={"q": "x"})

    agent, provider, mcp = build_agent(
        [
            FakeMessage(tool_calls=(call,)),
            FakeMessage(content="all done"),
        ]
    )

    assert agent.run("find something") == "all done"
    assert mcp.calls == [("search", {"q": "x"})]

    # The second request must show the assistant's tool call and
    # the tool result that answers it, correlated by id.
    second = provider.calls[1].messages

    assistant = [m for m in second if m["role"] == ASSISTANT_ROLE][-1]
    tool = [m for m in second if m["role"] == TOOL_ROLE][-1]

    assert assistant["tool_calls"][0].id == "call_0_abc"
    assert tool["tool_call_id"] == "call_0_abc"
    assert "search ran" in tool["content"]


def test_textless_tool_call_turn_does_not_raise():
    """A tool call with empty content is the normal case.

    Most models answer a tool request with no prose at all, so
    an empty assistant content field must be accepted when tool
    calls are present.
    """

    call = NeutralToolCall(id="call_0_abc", name="search", arguments={})

    agent, _, _ = build_agent(
        [
            FakeMessage(content="", tool_calls=(call,)),
            FakeMessage(content="finished"),
        ]
    )

    assert agent.run("go") == "finished"


def test_parallel_tool_calls_stay_correlated():

    calls = (
        NeutralToolCall(id="call_0_aaa", name="search", arguments={"q": "a"}),
        NeutralToolCall(id="call_1_bbb", name="lookup", arguments={"q": "b"}),
    )

    agent, provider, mcp = build_agent(
        [
            FakeMessage(tool_calls=calls),
            FakeMessage(content="both done"),
        ],
        tools=("search", "lookup"),
    )

    assert agent.run("do both") == "both done"
    assert [name for name, _ in mcp.calls] == ["search", "lookup"]

    tool_messages = [
        m for m in provider.calls[1].messages if m["role"] == TOOL_ROLE
    ]

    assert [m["tool_call_id"] for m in tool_messages] == [
        "call_0_aaa",
        "call_1_bbb",
    ]
    assert [m["name"] for m in tool_messages] == ["search", "lookup"]


def test_unknown_tool_is_reported_back_and_the_loop_continues():

    call = NeutralToolCall(id="call_0_abc", name="nope", arguments={})

    agent, provider, _ = build_agent(
        [
            FakeMessage(tool_calls=(call,)),
            FakeMessage(content="recovered"),
        ]
    )

    assert agent.run("go") == "recovered"

    tool = [
        m for m in provider.calls[1].messages if m["role"] == TOOL_ROLE
    ][-1]

    assert "nope" in tool["content"]


def test_empty_reply_is_retried_with_a_nudge():

    agent, provider, _ = build_agent(
        [
            FakeMessage(content=""),
            FakeMessage(content="second time lucky"),
        ],
        max_iterations=3,
    )

    assert agent.run("go") == "second time lucky"

    # The empty turn carries no information and must not be
    # recorded; what the model sees is the nudge instead.
    second = provider.calls[1].messages

    assert all(m["role"] != ASSISTANT_ROLE for m in second)
    assert "provide a response" in second[-1]["content"]


def test_empty_reply_on_the_last_iteration_reports_it():

    agent, _, _ = build_agent(
        [FakeMessage(content="")],
        max_iterations=1,
    )

    assert "did not receive a usable" in agent.run("go")


def test_iteration_limit_is_reported():
    """A model that keeps calling tools eventually runs out."""

    call = NeutralToolCall(id="call_0_abc", name="search", arguments={})

    agent, _, _ = build_agent(
        [FakeMessage(tool_calls=(call,)) for _ in range(2)],
        max_iterations=2,
    )

    assert "maximum number of" in agent.run("go")


def test_pre_requested_stop_raises_without_calling_the_provider():
    """A stop that lands before the run even starts must be honored
    at the very first checkpoint: no model call, no tool runs."""

    agent, provider, _ = build_agent([FakeMessage(content="done")])

    stop = StopRequest()
    stop.request_stop()

    with pytest.raises(StopRequested):
        agent.run("hi", stop=stop)

    assert provider.calls == []


def test_a_stop_during_a_tool_call_breaks_out_before_the_next_model_call():
    """Escape pressed while a tool executes should not cancel the
    tool that's already running — it stops the loop at the next
    iteration boundary, before any further model call."""

    call = NeutralToolCall(id="call_0_abc", name="search", arguments={})

    stop = StopRequest()
    provider = StopOnReplyProvider(
        stop,
        [FakeMessage(tool_calls=(call,)), FakeMessage(content="done")],
    )

    registry = ToolRegistry([_loop_tool("search")])
    mcp = FakeMCP(results={"search": text_result("search ran")})
    executor = ToolExecutor(mcp=mcp, registry=registry)

    agent = Agent(
        provider=provider,
        executor=executor,
        config=AgentConfig(max_iterations=5),
    )

    with pytest.raises(StopRequested) as exc_info:
        agent.run("go", stop=stop)

    # The tool call that was already in flight completed...
    assert [name for name, _ in mcp.calls] == ["search"]
    # ...but the loop stopped instead of paying for another model call.
    assert len(provider.calls) == 1
    # Partial work gathered before the stop is attached for display.
    assert exc_info.value.partial_answer
    assert "search ran" in exc_info.value.partial_answer


class FlakyThenHealthyMCP:
    """Fails the first call to a tool, then succeeds on every call
    after that — models a transient failure (a network blip, a
    momentarily unavailable server) that has nothing to do with the
    call's arguments being wrong."""

    def __init__(self):
        self.call_count = 0

    def call_tool(self, name, arguments):
        self.call_count += 1
        if self.call_count == 1:
            raise RuntimeError("transient network blip")
        return text_result(f"{name} ran")


def test_a_transient_tool_failure_does_not_permanently_block_a_later_retry():
    """Regression lock: ToolExecutor's "don't repeat a known
    failure" cache is documented as scoped to one request, but
    Agent built its executor once in __init__ and never reset it
    between run() calls — so a transient failure in one turn of a
    long-lived interactive session silently and permanently refused
    a legitimate retry of the exact same call in any later turn,
    even after the underlying problem was gone."""

    call_1 = NeutralToolCall(id="call_1", name="search", arguments={"q": "x"})
    call_2 = NeutralToolCall(id="call_2", name="search", arguments={"q": "x"})

    provider = FakeProvider(
        [
            FakeMessage(tool_calls=(call_1,)),
            FakeMessage(content="sorry, that failed"),
            FakeMessage(tool_calls=(call_2,)),
            FakeMessage(content="done"),
        ]
    )
    registry = ToolRegistry([_loop_tool("search")])
    mcp = FlakyThenHealthyMCP()

    registry = ToolRegistry([_loop_tool("search")])
    mcp = FlakyThenHealthyMCP()
    executor = ToolExecutor(mcp=mcp, registry=registry)

    agent = Agent(
        provider=provider,
        executor=executor,
        config=AgentConfig(max_iterations=5),
    )

    agent.run("search for x")
    agent.run("search for x again")

    # The second run's identical call must actually reach the MCP
    # server again, not be refused from the first run's failure
    # memory.
    assert mcp.call_count == 2


def test_iteration_limit_forces_a_tool_free_final_answer():
    """When the loop exhausts iterations mid-tool-work, it should ask
    for a tool-free final answer and report a structured stop reason."""

    call = NeutralToolCall(id="call_0_abc", name="search", arguments={})
    agent, provider, _ = build_agent(
        [
            FakeMessage(tool_calls=(call,)),
            FakeMessage(tool_calls=(call,)),
            FakeMessage(content="summary of work"),
        ],
        max_iterations=2,
    )

    result = agent.run_result("go")

    assert result.stop_reason == "iteration_limit"
    assert result.content == "summary of work"
    # The wrap-up request offered no tools.
    assert provider.calls[-1].tools == ()


def test_repeated_empty_replies_do_not_stack_nudges():
    agent, provider, _ = build_agent(
        [
            FakeMessage(content=""),
            FakeMessage(content=""),
            FakeMessage(content="done"),
        ],
        max_iterations=4,
        max_empty_retries=3,
    )

    assert agent.run("go") == "done"
    nudges = [
        message
        for message in provider.calls[-1].messages
        if message["role"] == "user"
        and "provide a response" in message["content"]
    ]
    assert len(nudges) == 1


def test_result_stop_reason_for_normal_and_empty_runs():
    agent, _, _ = build_agent([FakeMessage(content="hello")])
    assert agent.run_result("go").stop_reason == "answer"

    agent, _, _ = build_agent([FakeMessage(content="")], max_iterations=1)
    assert agent.run_result("go").stop_reason == "empty"


def test_tool_runner_scales_result_truncation_to_conversation_budget():
    from mcpeanut.agent.conversation import Conversation, ConversationLimits
    from mcpeanut.agent.tool_runner import ToolRunner
    from peanut_core.messages import NeutralToolCall

    conversation = Conversation(
        limits=ConversationLimits(max_messages=100, max_tokens=1000)
    )
    conversation.add_user("read it")
    call = NeutralToolCall(id="c1", name="big", arguments={})
    response = FakeMessage(tool_calls=(call,))
    mcp = FakeMCP(results={"big": text_result("z" * 6000)})
    registry = ToolRegistry([tool_def("big")])
    executor = ToolExecutor(mcp=mcp, registry=registry)
    runner = ToolRunner(executor)

    runner.run_tool_calls(response, conversation)

    tool_message = next(m for m in conversation.messages if m["role"] == "tool")
    assert len(tool_message["content"]) <= 1600
    assert "Result truncated" in tool_message["content"]


def test_agent_ask_model_trims_history_for_system_and_tool_schema_tokens():
    from types import SimpleNamespace
    from peanut_tools import ToolDefinition

    provider = FakeProvider([FakeMessage(content="ok")])
    provider.config = SimpleNamespace(
        context_length=2000, max_output_tokens=200
    )
    big_tool = ToolDefinition(
        name="big_schema",
        description="d" * 2000,
        input_schema={"type": "object", "properties": {}},
    )
    registry = ToolRegistry([big_tool])
    executor = ToolExecutor(mcp=FakeMCP(), registry=registry)
    agent = Agent(provider=provider, executor=executor)
    for i in range(12):
        agent.conversation.add_user(f"q{i} " + "q" * 200)
        agent.conversation.add_assistant(f"a{i} " + "a" * 200)
    before = len(agent.conversation.messages)

    agent._ask_model()

    assert len(provider.calls[0].messages) < before
    # Provider received the trimmed list, not the pre-trim snapshot.
    assert len(provider.calls[0].messages) == len(agent.conversation.messages)


def test_consecutive_empty_replies_are_capped_before_max_iterations():
    agent, provider, _ = build_agent(
        [FakeMessage(content=""), FakeMessage(content="")],
        max_iterations=6,
        max_empty_retries=2,
    )
    result = agent.run_result("go")
    assert result.stop_reason == "empty"
    assert result.iterations == 2
    assert len(provider.calls) == 2


def test_duplicate_tool_call_is_skipped_with_warning_and_progress_resets():
    call = NeutralToolCall(id="c1", name="search", arguments={"q": "x"})
    agent, provider, mcp = build_agent(
        [
            FakeMessage(tool_calls=(call,)),
            FakeMessage(tool_calls=(call,)),
            FakeMessage(content="done"),
        ],
        max_iterations=5,
    )
    result = agent.run_result("find x")
    assert result.stop_reason == "answer"
    assert mcp.calls == [("search", {"q": "x"})]
    # The second call got a warning tool result instead of executing.
    tool_messages = [
        m for m in provider.calls[2].messages if m["role"] == TOOL_ROLE
    ]
    assert "already attempted" in tool_messages[-1]["content"]


def test_repeated_no_progress_forces_tool_free_final_answer():
    call = NeutralToolCall(id="c1", name="search", arguments={"q": "x"})
    agent, provider, mcp = build_agent(
        [
            FakeMessage(tool_calls=(call,)),
            FakeMessage(tool_calls=(call,)),
            FakeMessage(tool_calls=(call,)),
            FakeMessage(content="summary from existing data"),
        ],
        max_iterations=6,
        no_progress_limit=2,
    )
    result = agent.run_result("loop")
    assert result.stop_reason == "no_progress"
    assert result.content == "summary from existing data"
    assert mcp.calls == [("search", {"q": "x"})]
    assert provider.calls[-1].tools == ()
    assert "no_progress" in provider.calls[-1].messages[-1]["content"].lower() or "repeated" in provider.calls[-1].messages[-1]["content"].lower()


def test_iteration_budget_context_and_wrapup_warning_are_injected():
    call = NeutralToolCall(id="c1", name="search", arguments={"q": "x"})
    agent, provider, _ = build_agent(
        [FakeMessage(tool_calls=(call,)), FakeMessage(content="done")],
        max_iterations=3,
        budget_warning_iters=2,
    )
    agent.run_result("work")
    first_system = provider.calls[0].system
    second_system = provider.calls[1].system
    assert "Step 1 of 3" in first_system
    assert "Wrap up now" not in first_system
    assert "Step 2 of 3" in second_system
    assert "Wrap up now" in second_system


def test_plain_loop_coerces_argument_types_before_execution():
    from peanut_tools import ToolDefinition

    tool = ToolDefinition(
        name="search",
        description="Search",
        input_schema={
            "type": "object",
            "properties": {
                "limit": {"type": "integer"},
                "verbose": {"type": "boolean"},
            },
            "required": ["limit"],
        },
    )
    call = NeutralToolCall(
        id="c1", name="search", arguments={"limit": "5", "verbose": "true"}
    )
    provider = FakeProvider(
        [FakeMessage(tool_calls=(call,)), FakeMessage(content="done")]
    )
    registry = ToolRegistry([tool])
    mcp = FakeMCP(results={"search": text_result("ok")})
    executor = ToolExecutor(mcp=mcp, registry=registry)
    agent = Agent(provider=provider, executor=executor)

    assert agent.run("go") == "done"
    assert mcp.calls == [("search", {"limit": 5, "verbose": True})]


def test_plain_loop_validation_failure_gives_correction_and_skips_mcp():
    from peanut_tools import ToolDefinition

    tool = ToolDefinition(
        name="search",
        description="Search",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["query", "limit"],
        },
    )
    bad = NeutralToolCall(
        id="bad", name="search", arguments={"query": "x", "limit": "bad"}
    )
    good = NeutralToolCall(
        id="good", name="search", arguments={"query": "x", "limit": 2}
    )
    provider = FakeProvider(
        [
            FakeMessage(tool_calls=(bad,)),
            FakeMessage(tool_calls=(good,)),
            FakeMessage(content="done"),
        ]
    )
    registry = ToolRegistry([tool])
    mcp = FakeMCP(results={"search": text_result("ok")})
    executor = ToolExecutor(mcp=mcp, registry=registry)
    agent = Agent(provider=provider, executor=executor)

    assert agent.run("go") == "done"
    assert mcp.calls == [("search", {"query": "x", "limit": 2})]

    correction = [
        message
        for message in provider.calls[1].messages
        if message["role"] == "tool"
    ][-1]["content"]
    assert "must be of type 'integer'" in correction
    assert "expected schema" in correction


def test_agent_result_reports_tool_call_and_token_metrics():
    from peanut_tools import ToolDefinition

    tool = ToolDefinition(
        name="search",
        description="Search records",
        input_schema={
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        },
    )
    call = NeutralToolCall(id="c1", name="search", arguments={"q": "x"})
    provider = FakeProvider(
        [FakeMessage(tool_calls=(call,)), FakeMessage(content="done")]
    )
    registry = ToolRegistry([tool])
    mcp = FakeMCP(results={"search": text_result("ok")})
    agent = Agent(provider=provider, executor=ToolExecutor(mcp=mcp, registry=registry))

    result = agent.run_result("go")
    assert result.tool_calls == 1
    assert result.tool_failures == 0
    assert result.skipped_duplicates == 0
    assert result.estimated_tokens > 0


def test_skipped_duplicate_count_and_validation_failure_count():
    from peanut_tools import ToolDefinition

    tool = ToolDefinition(
        name="search",
        description="Search records",
        input_schema={
            "type": "object",
            "properties": {"q": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["q", "limit"],
        },
    )
    bad = NeutralToolCall(
        id="bad", name="search", arguments={"q": "x", "limit": "nope"}
    )
    good = NeutralToolCall(
        id="good", name="search", arguments={"q": "x", "limit": 1}
    )
    provider = FakeProvider(
        [
            FakeMessage(tool_calls=(bad,)),
            FakeMessage(tool_calls=(good,)),
            FakeMessage(tool_calls=(good,)),
            FakeMessage(content="done"),
        ]
    )
    registry = ToolRegistry([tool])
    mcp = FakeMCP(results={"search": text_result("ok")})
    agent = Agent(provider=provider, executor=ToolExecutor(mcp=mcp, registry=registry))

    result = agent.run_result("go")
    assert result.stop_reason == "answer"
    assert result.tool_calls == 3
    assert result.tool_failures == 1
    assert result.skipped_duplicates == 1


def test_plain_loop_injects_scoped_lessons_from_matching_schema(tmp_path):
    from mcpeanut.improvement.lessons import LessonStore
    from mcpeanut.orchestration.example_writer import tool_schema_fingerprints

    tool = _loop_tool("search")
    tool_schema_hash = tool_schema_fingerprints((tool,))[1]["search"]
    lessons_path = tmp_path / "lessons.jsonl"
    store = LessonStore(lessons_path)
    store.record(
        "loop matching lesson",
        "step x: matching detail",
        role="agent_loop",
        tool_name="search",
        tool_schema_hash=tool_schema_hash,
    )
    store.record(
        "loop stale lesson",
        "step y: stale detail",
        role="agent_loop",
        tool_name="search",
        tool_schema_hash="old-schema",
    )
    provider = FakeProvider([FakeMessage(content="done")])
    registry = ToolRegistry([tool])
    agent = Agent(
        provider=provider,
        executor=ToolExecutor(mcp=FakeMCP(), registry=registry),
        config=AgentConfig(lessons_file=str(lessons_path)),
    )
    agent.run_result("go")
    system = provider.calls[0].system
    assert "loop matching lesson" in system
    assert "loop stale lesson" not in system


def test_plain_loop_records_scoped_validation_lesson(tmp_path):
    from mcpeanut.improvement.lessons import load_lessons
    from mcpeanut.orchestration.example_writer import tool_schema_fingerprints
    from peanut_tools import ToolDefinition

    tool = ToolDefinition(
        name="search",
        description="Search",
        input_schema={
            "type": "object",
            "properties": {"limit": {"type": "integer"}},
            "required": ["limit"],
        },
    )
    lessons_path = tmp_path / "lessons.jsonl"
    bad = NeutralToolCall(
        id="bad", name="search", arguments={"limit": "not-int"}
    )
    provider = FakeProvider(
        [FakeMessage(tool_calls=(bad,)), FakeMessage(content="done")]
    )
    registry = ToolRegistry([tool])
    agent = Agent(
        provider=provider,
        executor=ToolExecutor(mcp=FakeMCP(), registry=registry),
        config=AgentConfig(lessons_file=str(lessons_path)),
    )
    agent.run_result("go")

    lessons = load_lessons(lessons_path)
    assert len(lessons) == 1
    lesson = lessons[0]
    assert lesson["role"] == "agent_loop"
    assert lesson["source"] == "agent_loop"
    assert lesson["tool_name"] == "search"
    assert lesson["tool_schema_hash"] == tool_schema_fingerprints((tool,))[1]["search"]
    assert lesson["error_type"] == "validation"
    assert lesson["provider"] == "fake"
    assert lesson["model"] == "fake-model"
    assert lesson["run_id"]


def test_loop_emits_structured_iteration_telemetry(monkeypatch):
    from mcpeanut.agent import loop as loop_module

    events = []
    original_info = loop_module._logger.info

    def capture(message, extra=None, **kwargs):
        if extra and extra.get("event") == "agent_iteration":
            events.append(extra)
        return original_info(message, extra=extra, **kwargs)

    monkeypatch.setattr(loop_module._logger, "info", capture)

    call = NeutralToolCall(id="c1", name="search", arguments={"q": "x"})
    agent, _, _ = build_agent(
        [FakeMessage(tool_calls=(call,)), FakeMessage(content="done")]
    )
    result = agent.run_result("go")

    assert result.stop_reason == "answer"
    assert events
    assert events[0]["response_kind"] == "tool_calls"
    assert events[0]["tool_names"] == ["search"]
    assert events[0]["tool_calls_executed"] == 1
    assert events[-1]["response_kind"] == "answer"


def test_tool_policy_allowlist_blocks_unlisted_tool_before_mcp():
    denied = NeutralToolCall(id="d", name="search", arguments={"q": "x"})
    allowed = NeutralToolCall(id="a", name="allowed", arguments={"q": "x"})
    provider = FakeProvider(
        [
            FakeMessage(tool_calls=(denied,)),
            FakeMessage(tool_calls=(allowed,)),
            FakeMessage(content="done"),
        ]
    )
    registry = ToolRegistry([_loop_tool("search"), _loop_tool("allowed")])
    mcp = FakeMCP(
        results={
            "search": text_result("search ran"),
            "allowed": text_result("allowed ran"),
        }
    )
    agent = Agent(
        provider=provider,
        executor=ToolExecutor(mcp=mcp, registry=registry),
        config=AgentConfig(tool_allowlist=("allowed",)),
    )
    assert agent.run_result("go").content == "done"
    assert [name for name, _ in mcp.calls] == ["allowed"]
    first_tool_msg = [
        m for m in provider.calls[1].messages if m["role"] == "tool"
    ][-1]["content"]
    assert "not in tools.allow" in first_tool_msg


def test_tool_policy_deny_wins_over_allow():
    call = NeutralToolCall(id="d", name="search", arguments={"q": "x"})
    provider = FakeProvider(
        [FakeMessage(tool_calls=(call,)), FakeMessage(content="done")]
    )
    registry = ToolRegistry([_loop_tool("search")])
    mcp = FakeMCP(results={"search": text_result("search ran")})
    agent = Agent(
        provider=provider,
        executor=ToolExecutor(mcp=mcp, registry=registry),
        config=AgentConfig(
            tool_allowlist=("search",), tool_denylist=("search",)
        ),
    )
    agent.run_result("go")
    assert mcp.calls == []
    tool_msg = [
        m for m in provider.calls[1].messages if m["role"] == "tool"
    ][-1]["content"]
    assert "denied by tools.deny" in tool_msg


def test_mutation_approval_fails_closed_without_callback():
    from peanut_tools import ToolDefinition

    mutating = ToolDefinition(
        name="write_doc",
        description="Write",
        input_schema={"type": "object", "properties": {}, "additionalProperties": True},
        read_only=False,
    )
    read_only = ToolDefinition(
        name="read_doc",
        description="Read",
        input_schema={"type": "object", "properties": {}, "additionalProperties": True},
        read_only=True,
    )
    write_call = NeutralToolCall(id="w", name="write_doc", arguments={"x": 1})
    read_call = NeutralToolCall(id="r", name="read_doc", arguments={"x": 1})
    provider = FakeProvider(
        [
            FakeMessage(tool_calls=(write_call,)),
            FakeMessage(tool_calls=(read_call,)),
            FakeMessage(content="done"),
        ]
    )
    registry = ToolRegistry([mutating, read_only])
    mcp = FakeMCP(
        results={
            "write_doc": text_result("written"),
            "read_doc": text_result("read"),
        }
    )
    agent = Agent(
        provider=provider,
        executor=ToolExecutor(mcp=mcp, registry=registry),
        config=AgentConfig(require_approval_for_mutations=True),
    )
    result = agent.run_result("go")
    assert result.stop_reason == "answer"
    assert [name for name, _ in mcp.calls] == ["read_doc"]
    write_msg = [
        m for m in provider.calls[1].messages if m["role"] == "tool"
    ][-1]["content"]
    assert "requires explicit approval" in write_msg


def test_mutation_approval_callback_can_grant_mutating_tool():
    from peanut_tools import ToolDefinition

    mutating = ToolDefinition(
        name="write_doc",
        description="Write",
        input_schema={"type": "object", "properties": {}, "additionalProperties": True},
        read_only=False,
    )
    call = NeutralToolCall(id="w", name="write_doc", arguments={"x": 1})
    provider = FakeProvider(
        [FakeMessage(tool_calls=(call,)), FakeMessage(content="done")]
    )
    registry = ToolRegistry([mutating])
    mcp = FakeMCP(results={"write_doc": text_result("written")})
    approvals = []
    agent = Agent(
        provider=provider,
        executor=ToolExecutor(mcp=mcp, registry=registry),
        config=AgentConfig(require_approval_for_mutations=True),
        approval_callback=lambda name, definition: approvals.append(name) or True,
    )
    assert agent.run_result("go").content == "done"
    assert approvals == ["write_doc"]
    assert [name for name, _ in mcp.calls] == ["write_doc"]


def test_readonly_tool_calls_in_one_turn_run_in_parallel_preserving_order():
    import threading
    from peanut_tools import ToolDefinition

    barrier = threading.Barrier(2, timeout=2)

    class BarrierMCP:
        def __init__(self):
            self.calls = []

        def call_tool(self, name, arguments):
            self.calls.append(name)
            barrier.wait()
            return text_result(f"{name} result")

    def ro(name):
        return ToolDefinition(
            name=name,
            description="Read-only test tool",
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": True,
            },
            read_only=True,
        )

    first = NeutralToolCall(id="c1", name="read_a", arguments={"x": 1})
    second = NeutralToolCall(id="c2", name="read_b", arguments={"x": 2})
    provider = FakeProvider(
        [
            FakeMessage(tool_calls=(first, second)),
            FakeMessage(content="done"),
        ]
    )
    registry = ToolRegistry([ro("read_a"), ro("read_b")])
    mcp = BarrierMCP()
    agent = Agent(
        provider=provider,
        executor=ToolExecutor(mcp=mcp, registry=registry),
    )
    result = agent.run_result("go")
    assert result.stop_reason == "answer"
    assert sorted(mcp.calls) == ["read_a", "read_b"]
    # Results were appended in original call order, not completion order.
    tool_messages = [
        m for m in provider.calls[1].messages if m["role"] == "tool"
    ]
    assert "read_a result" in tool_messages[-2]["content"]
    assert "read_b result" in tool_messages[-1]["content"]
    assert tool_messages[-2]["tool_call_id"] == "c1"
    assert tool_messages[-1]["tool_call_id"] == "c2"


def test_mutating_tool_calls_stay_sequential_even_in_same_turn():
    import threading
    from peanut_tools import ToolDefinition

    class RecordingMCP:
        def __init__(self):
            self.calls = []
            self.active = 0
            self.max_active = 0
            self.lock = threading.Lock()

        def call_tool(self, name, arguments):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            self.calls.append(name)
            with self.lock:
                self.active -= 1
            return text_result(f"{name} ok")

    def tool(name, read_only):
        return ToolDefinition(
            name=name,
            description="Tool",
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": True,
            },
            read_only=read_only,
        )

    first = NeutralToolCall(id="c1", name="read_a", arguments={})
    second = NeutralToolCall(id="c2", name="write_b", arguments={})
    provider = FakeProvider(
        [
            FakeMessage(tool_calls=(first, second)),
            FakeMessage(content="done"),
        ]
    )
    registry = ToolRegistry([tool("read_a", True), tool("write_b", False)])
    mcp = RecordingMCP()
    agent = Agent(
        provider=provider,
        executor=ToolExecutor(mcp=mcp, registry=registry),
    )
    assert agent.run_result("go").content == "done"
    assert mcp.calls == ["read_a", "write_b"]
    assert mcp.max_active == 1
