"""Built-in system_info tools: MCPeanut querying itself.

Regression context: asked "is the daemon running?", the model
hallucinated ``system_info.check_daemon_status()`` — no such tool
existed, so the orchestrator could only report that the output
was "not provided in the completed steps". These tests drive the
tools through the real ToolExecutor + MCPServerManager routing
the agent loop and orchestrator both use.
"""

from __future__ import annotations

import json

from peanut_mcp import MCPServerManager
from peanut_tools import ToolCall, ToolExecutor, ToolRegistry

from mcpeanut.daemon.protocol import DaemonResponse
from mcpeanut.internal_tools import InternalState, register_system_info_tools


def build_executor():
    manager = MCPServerManager()
    state = InternalState(
        provider="ollama",
        model="m1",
        servers_file="servers.json",
    )
    register_system_info_tools(manager, state)

    registry = ToolRegistry.from_mcp(manager.list_tools())
    executor = ToolExecutor(mcp=manager, registry=registry)
    return executor, manager, registry, state


def call_json(executor, name, arguments=None):
    result = executor.execute(ToolCall(name=name, arguments=arguments or {}))
    assert not result.is_error, result.text
    return json.loads(result.text)


def test_all_system_info_tools_are_registered():
    _executor, manager, _registry, _state = build_executor()

    names = {tool["name"] for tool in manager.list_tools()}

    assert names == {
        "system_info.check_daemon_status",
        "system_info.get_config",
        "system_info.list_servers",
        "system_info.list_tools",
        "system_info.info",
        "system_info.list_providers",
        "system_info.list_models",
    }


def test_daemon_status_reports_not_running(monkeypatch):
    monkeypatch.setattr(
        "mcpeanut.internal_tools.send_request",
        lambda request, socket_path, timeout=2.0: DaemonResponse(
            ok=False, error="daemon not running"
        ),
    )
    executor, _manager, _registry, _state = build_executor()

    payload = call_json(executor, "system_info.check_daemon_status")

    assert payload["running"] is False
    assert "mcpeanut daemon start" in payload["hint"]


def test_daemon_status_reports_running_details(monkeypatch):
    monkeypatch.setattr(
        "mcpeanut.internal_tools.send_request",
        lambda request, socket_path, timeout=2.0: DaemonResponse(
            ok=True,
            result={
                "daemon": "running",
                "pid": 4242,
                "workspace": "C:/work",
            },
        ),
    )
    executor, _manager, _registry, _state = build_executor()

    payload = call_json(executor, "system_info.check_daemon_status")

    assert payload["running"] is True
    assert payload["pid"] == 4242
    assert payload["workspace"] == "C:/work"


def test_get_config_reports_sections_and_filters_by_section():
    executor, _manager, _registry, _state = build_executor()

    payload = call_json(executor, "system_info.get_config")

    assert set(payload) >= {
        "user_settings",
        "defaults",
        "current",
        "servers_file",
        "daemon",
        "logging",
    }
    assert payload["current"] == {"provider": "ollama", "model": "m1"}
    assert payload["servers_file"] == "servers.json"
    assert payload["defaults"]["provider"]
    assert "socket_path" in payload["daemon"]

    only_current = call_json(
        executor, "system_info.get_config", {"section": "current"}
    )
    assert only_current == {"current": {"provider": "ollama", "model": "m1"}}

    bad = executor.execute(
        ToolCall(name="system_info.get_config", arguments={"section": "nope"})
    )
    assert bad.is_error
    assert "current" in bad.text  # the error names the valid sections


def test_list_providers_names_the_current_one():
    executor, _manager, _registry, _state = build_executor()

    payload = call_json(executor, "system_info.list_providers")

    assert "ollama" in payload["providers"]
    assert "llama.cpp" in payload["providers"]
    assert payload["current"] == "ollama"


def test_list_models_rejects_an_unknown_provider():
    executor, _manager, _registry, _state = build_executor()

    result = executor.execute(
        ToolCall(
            name="system_info.list_models", arguments={"provider": "nope"}
        )
    )

    assert result.is_error
    assert "ollama" in result.text


def test_list_models_for_llama_cpp_reports_the_configured_path():
    """llama.cpp must not be constructed (GGUF load) just to list
    models: the configured path is reported directly."""

    executor, _manager, _registry, state = build_executor()
    state.provider = "llama.cpp"
    state.model = r"C:\models\some-model.gguf"

    payload = call_json(
        executor, "system_info.list_models", {"provider": "llama_cpp"}
    )

    assert payload["provider"] == "llama.cpp"
    assert payload["models"] == [r"C:\models\some-model.gguf"]


def test_info_reflects_live_state():
    executor, _manager, _registry, state = build_executor()
    state.provider = "llama.cpp"
    state.model = "some-model.gguf"

    payload = call_json(executor, "system_info.info")

    assert payload["provider"] == "llama.cpp"
    assert payload["model"] == "some-model.gguf"
    assert payload["tool_count"] >= 7
    assert payload["mcp_servers"] == []
