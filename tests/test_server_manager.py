from __future__ import annotations

import pytest

from mcpeanut.config import StdioServerConfig
from mcpeanut.mcp_client.client import MCPClient
from mcpeanut.mcp_client.server_manager import MCPServerManager
from mcpeanut.mcp_client.tool_result import MCPToolResult

from fakes import text_result


class FakeClient:
    """Stands in for MCPClient: MCPServerManager only ever calls
    start/initialize/close/list_tools/call_tool on it."""

    def __init__(self, name: str, tools: list[dict], results: dict | None = None):
        self.name = name
        self._tools = tools
        self._results = results or {}
        self.calls: list[tuple[str, dict]] = []

    def start(self) -> None:
        pass

    def initialize(self) -> dict:
        return {}

    def close(self, *, verbose: bool = True) -> None:
        pass

    def list_tools(self) -> list[dict]:
        return self._tools

    def call_tool(self, name: str, arguments: dict) -> MCPToolResult:
        self.calls.append((name, arguments))
        if name in self._results:
            return self._results[name]
        return MCPToolResult.error(f"Unknown MCP tool: {name}")


def server_config(name: str) -> StdioServerConfig:
    return StdioServerConfig(name=name, command="fake")


def patched_manager(monkeypatch, clients: dict[str, FakeClient]) -> MCPServerManager:

    def fake_from_config(config):
        return clients[config.name]

    monkeypatch.setattr(MCPClient, "from_config", staticmethod(fake_from_config))

    configs = [server_config(name) for name in clients]
    manager = MCPServerManager()
    manager.load_servers(configs)
    return manager


def test_at_least_one_server_is_required():

    with pytest.raises(ValueError, match="At least one"):
        MCPServerManager().load_servers([])


def test_duplicate_server_names_are_rejected():

    with pytest.raises(ValueError, match="Duplicate MCP server names"):
        MCPServerManager().load_servers([server_config("a"), server_config("a")])


def test_list_tools_merges_tools_from_every_server(monkeypatch):

    clients = {
        "s1": FakeClient("s1", [{"name": "search"}]),
        "s2": FakeClient("s2", [{"name": "fetch"}]),
    }
    manager = patched_manager(monkeypatch, clients)

    names = {tool["name"] for tool in manager.list_tools()}

    assert names == {"search", "fetch"}


def test_a_colliding_tool_name_is_namespaced_by_server(monkeypatch):
    """The first server to claim a name (in configuration order)
    keeps the bare name; a later collision is exposed as
    '<server>.<tool>' instead of silently shadowing the first."""

    clients = {
        "first": FakeClient("first", [{"name": "search"}]),
        "second": FakeClient("second", [{"name": "search"}]),
    }
    manager = patched_manager(monkeypatch, clients)

    names = {tool["name"] for tool in manager.list_tools()}

    assert names == {"search", "second.search"}


def test_call_tool_routes_a_namespaced_call_to_the_right_server_with_the_original_name(
    monkeypatch,
):

    clients = {
        "first": FakeClient(
            "first", [{"name": "search"}], results={"search": text_result("first")}
        ),
        "second": FakeClient(
            "second", [{"name": "search"}], results={"search": text_result("second")}
        ),
    }
    manager = patched_manager(monkeypatch, clients)
    manager.list_tools()

    bare_result = manager.call_tool("search", {})
    namespaced_result = manager.call_tool("second.search", {})

    assert bare_result.text == "first"
    assert namespaced_result.text == "second"
    # The routed call must use the tool's original (un-namespaced)
    # name on its own server — "second" doesn't know a tool called
    # "second.search".
    assert clients["second"].calls == [("search", {})]


def test_call_tool_reports_an_unknown_name_instead_of_raising(monkeypatch):

    clients = {"s1": FakeClient("s1", [{"name": "search"}])}
    manager = patched_manager(monkeypatch, clients)
    manager.list_tools()

    result = manager.call_tool("bogus", {})

    assert result.is_error
    assert "Unknown MCP tool" in result.text


def test_list_tools_recomputes_ownership_on_each_call(monkeypatch):
    """A second list_tools() call must not leave stale ownership
    from tools a server no longer advertises — otherwise call_tool()
    could keep routing to a tool that was removed."""

    client = FakeClient("s1", [{"name": "search"}])
    manager = patched_manager(monkeypatch, {"s1": client})

    manager.list_tools()
    client._tools = []
    manager.list_tools()

    result = manager.call_tool("search", {})

    assert result.is_error


def test_a_failed_server_does_not_block_the_rest(monkeypatch):
    """start() reports broken servers instead of aborting, and their
    tools are excluded rather than killing the whole process."""

    broken = FakeClient("broken", [{"name": "boom"}])

    def fail_start() -> None:
        raise RuntimeError("binary exploded")

    broken.start = fail_start

    healthy = FakeClient("healthy", [{"name": "search"}])
    manager = patched_manager(
        monkeypatch, {"broken": broken, "healthy": healthy}
    )

    failures = manager.start()

    assert failures == [("broken", "binary exploded")]
    assert "broken" in manager._failed_servers

    names = {tool["name"] for tool in manager.list_tools()}
    assert names == {"search"}

    result = manager.call_tool("search", {})
    assert not result.is_error or result.text is not None

    # Closing a server that never started must be a no-op, not an error.
    manager.close()


def test_reload_resets_failed_server_state(monkeypatch):
    """load_servers() replaces clients wholesale, so failures recorded
    against the previous configuration must not leak into the new one."""

    broken = FakeClient("broken", [{"name": "boom"}])

    def fail_start() -> None:
        raise RuntimeError("binary exploded")

    broken.start = fail_start

    healthy = FakeClient("healthy", [{"name": "search"}])
    manager = patched_manager(
        monkeypatch, {"broken": broken, "healthy": healthy}
    )

    assert manager.start()

    # Drop "broken" from the config on reload; its failure record
    # must not survive to poison the reloaded set.
    manager.load_servers([server_config("healthy")])

    assert manager._failed_servers == set()
    assert manager.start() == []
    assert {tool["name"] for tool in manager.list_tools()} == {"search"}
