from __future__ import annotations

from peanut_tools import ToolCall, ToolDefinition, ToolExecutor, ToolRegistry
from peanut_mcp import MCPToolResult

from fakes import FakeMCP, text_result, tool_def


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


def test_tool_returned_error_result_is_blocked_on_repeat():
    """MCP tool-level error results (is_error=True, no exception) must
    also enter failure memory so a model cannot loop on the same call."""

    registry = ToolRegistry([tool_def("lookup")])
    error_result = MCPToolResult.error("not found: record 42")
    mcp = FakeMCP(results={"lookup": error_result})
    executor = ToolExecutor(mcp=mcp, registry=registry)
    call = ToolCall(name="lookup", arguments={"id": 42})

    first = executor.execute(call)
    assert first.is_error and "not found" in first.text

    second = executor.execute(call)
    assert second.is_error
    assert "failed previously" in second.text
    assert "not found: record 42" in second.text
    assert mcp.calls == [("lookup", {"id": 42})]


def test_read_only_success_is_cached_within_a_run_and_reset_clears_it():
    tool = ToolDefinition(
        name="read_doc",
        description="Read a document.",
        input_schema={"type": "object", "properties": {}},
        read_only=True,
    )
    registry = ToolRegistry([tool])
    mcp = FakeMCP(results={"read_doc": text_result("contents")})
    executor = ToolExecutor(mcp=mcp, registry=registry)
    call = ToolCall(name="read_doc", arguments={"path": "a.txt"})

    first = executor.execute(call)
    assert first.text == "contents"
    assert len(mcp.calls) == 1

    second = executor.execute(call)
    assert "Duplicate call" in second.text
    assert second.metadata.get("cache_hit") is True
    assert len(mcp.calls) == 1

    executor.reset_failure_memory()
    third = executor.execute(call)
    assert third.text == "contents"
    assert len(mcp.calls) == 2


def test_non_read_only_success_is_not_cached():
    registry = ToolRegistry([tool_def("write_doc")])
    mcp = FakeMCP(results={"write_doc": text_result("ok")})
    executor = ToolExecutor(mcp=mcp, registry=registry)
    call = ToolCall(name="write_doc", arguments={"path": "a.txt"})

    assert executor.execute(call).text == "ok"
    assert executor.execute(call).text == "ok"
    assert len(mcp.calls) == 2


def test_from_mcp_reads_readonly_annotation():
    tool = ToolDefinition.from_mcp(
        {
            "name": "read_file",
            "description": "Read a file",
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": True},
        }
    )
    assert tool.read_only is True
    assert ToolDefinition.from_dict(tool.to_dict()).read_only is True
    assert ToolDefinition.from_dict(tool_def("x").to_dict()).read_only is False


def test_truncation_keeps_head_and_tail_and_respects_limit():
    registry = ToolRegistry([tool_def("big")])
    body = "HEAD" + ("x" * 2000) + "TAIL"
    mcp = FakeMCP(results={"big": text_result(body)})
    executor = ToolExecutor(mcp=mcp, registry=registry)
    result = executor.execute(ToolCall(name="big", arguments={}), max_result_chars=300)
    assert result.metadata.get("truncated") is True
    assert result.metadata.get("original_length") == len(body)
    assert len(result.text) <= 300
    assert result.text.startswith("HEAD")
    assert "TAIL" in result.text
    assert "Result truncated" in result.text
