from __future__ import annotations

from peanut_tools import ToolCall, ToolExecutor, ToolRegistry

from fakes import FakeMCP, tool_def


def build_executor():

    registry = ToolRegistry([tool_def("flaky")])
    mcp = FakeMCP(raises={"flaky": RuntimeError("connection reset")})
    executor = ToolExecutor(mcp=mcp, registry=registry)

    return executor, mcp


def test_a_repeated_call_after_a_failure_is_short_circuited():
    """The guard this test locks in is what makes scoping it to one
    run necessary in the first place."""

    executor, mcp = build_executor()
    call = ToolCall(name="flaky", arguments={"q": "x"})

    first = executor.execute(call)
    assert first.is_error
    assert "connection reset" in first.text

    second = executor.execute(call)
    assert second.is_error
    assert "failed previously" in second.text
    # The second call never reached the MCP server at all.
    assert mcp.calls == [("flaky", {"q": "x"})]


def test_reset_failure_memory_allows_a_fresh_attempt():
    """Regression lock for the cross-run poisoning bug: one
    Orchestrator/ToolExecutor instance serves many prompts, so a
    failure in one conversation must not permanently block a
    retry of the same call in a later, unrelated one."""

    executor, mcp = build_executor()
    call = ToolCall(name="flaky", arguments={"q": "x"})

    executor.execute(call)
    executor.execute(call)
    assert len(mcp.calls) == 1, "second call should have been short-circuited"

    executor.reset_failure_memory()

    third = executor.execute(call)

    assert third.is_error
    assert "failed previously" not in third.text
    assert len(mcp.calls) == 2, "a fresh attempt should reach the MCP server"


def test_replace_all_swaps_tools_in_place_for_existing_holders():
    """Reload regression: /reload loaded 21 tools into the runner
    while /tools — holding the startup registry object — still
    showed none. replace_all mutates that shared object so every
    holder sees the new set without being re-pointed."""

    registry = ToolRegistry()
    holder_view = registry  # e.g. the CommandHandler's snapshot

    registry.replace_all([tool_def("search"), tool_def("lookup")])

    assert [t.name for t in holder_view.definitions] == ["search", "lookup"]

    registry.replace_all([tool_def("search")])

    assert [t.name for t in holder_view.definitions] == ["search"]
