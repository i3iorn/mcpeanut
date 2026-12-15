"""MCPServerManager local (built-in) tool registration.

Local tools back MCPeanut's system_info self-knowledge tools:
they must list alongside external server tools, dispatch
in-process, claim their names first, and survive load_servers()
reloads — a /reload must never silently drop them.
"""

from __future__ import annotations

import pytest

from peanut_mcp import MCPServerManager, MCPToolResult, TcpServerConfig


def text_tool(name: str) -> dict:
    return {
        "name": name,
        "description": f"{name} description",
        "inputSchema": {"type": "object", "properties": {}},
    }


def ok_handler(text: str = "ok"):
    def handle(arguments):
        return MCPToolResult(content=[{"type": "text", "text": text}])

    return handle


def test_local_tools_list_and_dispatch_without_external_servers():
    manager = MCPServerManager()
    manager.register_local_tools(
        "system_info",
        [text_tool("system_info.check_daemon_status")],
        {"system_info.check_daemon_status": ok_handler("not running")},
    )

    assert [
        tool["name"] for tool in manager.list_tools()
    ] == ["system_info.check_daemon_status"]

    result = manager.call_tool("system_info.check_daemon_status", {})

    assert not result.is_error
    assert result.text == "not running"


def test_registering_mismatched_definitions_and_handlers_is_rejected():
    manager = MCPServerManager()

    with pytest.raises(ValueError, match="disagree"):
        manager.register_local_tools(
            "system_info",
            [text_tool("system_info.check_daemon_status")],
            {"system_info.other": ok_handler()},
        )


def test_a_failing_local_handler_returns_an_error_result():
    manager = MCPServerManager()

    def boom(arguments):
        raise RuntimeError("kapow")

    manager.register_local_tools(
        "system_info",
        [text_tool("system_info.explode")],
        {"system_info.explode": boom},
    )

    result = manager.call_tool("system_info.explode", {})

    assert result.is_error
    assert "kapow" in result.text


def test_local_tools_survive_a_load_servers_reload():
    manager = MCPServerManager()
    manager.register_local_tools(
        "system_info",
        [text_tool("system_info.check_daemon_status")],
        {"system_info.check_daemon_status": ok_handler("still here")},
    )

    manager.load_servers(
        [TcpServerConfig(name="dummy", host="127.0.0.1", port=1)]
    )

    result = manager.call_tool("system_info.check_daemon_status", {})

    assert not result.is_error
    assert result.text == "still here"
    # The reload also cleared the previous startup failures.
    assert manager.start_failures == []


def test_first_local_server_wins_a_name_collision():
    manager = MCPServerManager()
    manager.register_local_tools(
        "first", [text_tool("shared.tool")], {"shared.tool": ok_handler("first")}
    )
    manager.register_local_tools(
        "second",
        [text_tool("shared.tool")],
        {"shared.tool": ok_handler("second")},
    )

    listed = [tool["name"] for tool in manager.list_tools()]

    assert listed == ["shared.tool"]
    assert manager.call_tool("shared.tool", {}).text == "first"


def test_start_with_no_external_servers_keeps_local_tools_available():
    manager = MCPServerManager()
    manager.register_local_tools(
        "system_info",
        [text_tool("system_info.info")],
        {"system_info.info": ok_handler("local ok")},
    )

    assert manager.start() == []
    assert manager.start_failures == []
    assert [tool["name"] for tool in manager.list_tools()] == [
        "system_info.info"
    ]
    assert manager.call_tool("system_info.info", {}).text == "local ok"
    manager.close(verbose=False)
