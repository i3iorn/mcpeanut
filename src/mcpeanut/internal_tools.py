"""Built-in ``system_info`` tools: MCPeanut answering questions about itself.

These are registered on the MCPServerManager as local (in-process)
tools via :meth:`peanut_mcp.MCPServerManager.register_local_tools`
alongside the built-in ``workspace.*`` tools (see
:mod:`mcpeanut.builtin_tools`), so they flow through the same
registry/executor plumbing as external tools — including across
``/reload`` — in both the plain agent loop and the orchestrator. They
are always available, even when no external MCP server or servers-file
is configured.

Handlers report the daemon and configuration *as they are now*:
the daemon is probed over IPC on every call, and user settings are
re-read from disk, so answers stay correct across `/provider`
switches and config edits.
"""

from __future__ import annotations

import dataclasses
import json
import platform
from dataclasses import dataclass
from typing import Any, Callable

from peanut_logging import get_logger
from peanut_mcp import MCPServerManager, MCPToolResult
from peanut_providers import ModelSettings, available_providers, create_provider

from .config.daemon_config import DaemonConfig
from .config.logging_config import load_logging_config
from .config.runtime import DEFAULT_MODEL, DEFAULT_PROVIDER
from .config.user import USER_OPTIONS, get_user_setting
from .daemon.ipc import default_socket_path, send_request
from .daemon.protocol import DaemonRequest

_logger = get_logger(__name__)


@dataclass
class InternalState:
    """Live values the system_info handlers report that cannot be
    re-read from disk: which provider/model this process is using
    right now (kept current by the interactive session on switches)
    and which servers file was resolved for this run."""

    provider: str = ""
    model: str = ""
    servers_file: str | None = None
    base_url: str | None = None


def _result(payload: dict[str, Any]) -> MCPToolResult:
    """A successful tool result carrying ``payload`` as JSON text."""

    return MCPToolResult(
        content=[
            {
                "type": "text",
                "text": json.dumps(payload, indent=2, default=str),
            }
        ]
    )


# Same aliasing the interactive /provider command accepts; kept
# local so this module does not import the CLI layer.
_PROVIDER_ALIASES = {
    "llama_cpp": "llama.cpp",
    "llama-cpp": "llama.cpp",
    "llamacpp": "llama.cpp",
}


def _normalize_provider_name(name: str) -> str:
    normalized = name.strip().lower()
    return _PROVIDER_ALIASES.get(normalized, normalized)


_Handler = Callable[[dict[str, Any]], MCPToolResult]


def register_system_info_tools(
    mcp: MCPServerManager,
    state: InternalState,
) -> None:
    """Register the ``system_info.*`` tools on ``mcp``.

    ``state`` is read live on every call, so mutating it (as the
    interactive session does on model/provider switches) is enough
    to keep answers current; no re-registration is needed.
    """

    def check_daemon_status(arguments: dict[str, Any]) -> MCPToolResult:
        config = DaemonConfig.load()
        socket_path = config.socket_path or default_socket_path()

        try:
            response = send_request(
                DaemonRequest(cmd="status"), socket_path, timeout=2.0
            )
        except Exception as exc:  # corrupt port file, bad socket, ...
            return _result(
                {
                    "running": False,
                    "socket": socket_path,
                    "detail": str(exc),
                    "hint": "Start the daemon with: mcpeanut daemon start",
                }
            )

        if response.ok:
            return _result(
                {
                    "running": True,
                    "socket": socket_path,
                    **(response.result or {}),
                }
            )

        return _result(
            {
                "running": False,
                "socket": socket_path,
                "daemon_enabled": config.enabled,
                "detail": response.error or "daemon not running",
                "hint": "Start the daemon with: mcpeanut daemon start",
            }
        )

    def get_config(arguments: dict[str, Any]) -> MCPToolResult:
        payload: dict[str, Any] = {
            "user_settings": {
                key: get_user_setting(key) for key in USER_OPTIONS
            },
            "defaults": {
                "provider": DEFAULT_PROVIDER,
                "model": DEFAULT_MODEL,
            },
            "current": {
                "provider": state.provider,
                "model": state.model,
            },
            "base_url": state.base_url,
            "servers_file": state.servers_file,
            "daemon": dataclasses.asdict(DaemonConfig.load()),
            "logging": dataclasses.asdict(load_logging_config()),
        }

        section = arguments.get("section")
        if isinstance(section, str) and section.strip():
            section = section.strip()
            if section not in payload:
                return MCPToolResult.error(
                    f"Unknown config section {section!r}. "
                    f"Available sections: {', '.join(sorted(payload))}."
                )
            return _result({section: payload[section]})

        return _result(payload)

    def list_servers(arguments: dict[str, Any]) -> MCPToolResult:
        failures = dict(mcp.start_failures)

        servers = []
        for name in mcp.server_names:
            entry: dict[str, Any] = {
                "name": name,
                "status": "failed" if name in failures else "running",
            }
            if name in failures:
                entry["error"] = failures[name]
            servers.append(entry)

        return _result(
            {"servers": servers, "servers_file": state.servers_file}
        )

    def list_tools(arguments: dict[str, Any]) -> MCPToolResult:
        tools = [
            {
                "name": tool.get("name"),
                "description": tool.get("description", ""),
            }
            for tool in mcp.list_tools()
        ]
        return _result({"tools": tools, "count": len(tools)})

    def info(arguments: dict[str, Any]) -> MCPToolResult:
        try:
            from importlib.metadata import version

            package_version = version("mcpeanut")
        except Exception:
            package_version = "unknown"

        return _result(
            {
                "name": "mcpeanut",
                "version": package_version,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "provider": state.provider,
                "model": state.model,
                "servers_file": state.servers_file,
                "mcp_servers": mcp.server_names,
                "tool_count": len(mcp.list_tools()),
            }
        )

    def list_providers(arguments: dict[str, Any]) -> MCPToolResult:
        return _result(
            {
                "providers": available_providers(),
                "current": state.provider,
            }
        )

    def list_models(arguments: dict[str, Any]) -> MCPToolResult:
        requested = arguments.get("provider")
        provider_name = (
            requested.strip()
            if isinstance(requested, str) and requested.strip()
            else state.provider
        )
        normalized = _normalize_provider_name(provider_name)
        available = available_providers()
        canonical = next(
            (name for name in available if name.lower() == normalized), None
        )

        if canonical is None:
            return MCPToolResult.error(
                f"Unknown provider {provider_name!r}. "
                f"Available: {', '.join(available)}."
            )

        # Constructing a llama.cpp client loads the GGUF just to
        # answer "which models exist?" — and it can only ever
        # report the one file it was told to load. Report the
        # configured model without constructing anything.
        if canonical == "llama.cpp":
            models = (
                [state.model]
                if canonical == state.provider and state.model
                else []
            )
            return _result(
                {
                    "provider": canonical,
                    "models": models,
                    "note": (
                        "llama.cpp serves one GGUF file at a time; "
                        "the configured model path is the only "
                        "model reported without loading it."
                    ),
                }
            )

        settings_model = (
            state.model
            if canonical == state.provider and state.model
            else "default"
        )
        client = create_provider(
            canonical,
            ModelSettings(
                model=settings_model,
                context_length=4096,
                max_output_tokens=256,
                base_url=(
                    state.base_url
                    if canonical == state.provider
                    else None
                ),
            ),
        )

        try:
            reported = client.models
            models = list(reported() if callable(reported) else reported)
        except Exception as exc:
            return MCPToolResult.error(
                f"Could not list models for provider {canonical!r}: {exc}"
            )

        return _result({"provider": canonical, "models": models})

    tools: list[dict[str, Any]] = [
        {
            "name": "system_info.check_daemon_status",
            "description": (
                "Check whether the MCPeanut background daemon is "
                "running. Returns running=true with the daemon's "
                "PID and workspace when it is, or running=false "
                "with the socket path and how to start it when it "
                "is not."
            ),
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "system_info.get_config",
            "description": (
                "Read MCPeanut's effective configuration: persisted "
                "user settings, built-in provider/model defaults, "
                "the provider/model this session is currently "
                "using, the resolved MCP servers file, and the "
                "daemon and logging configuration. Pass an "
                "optional section name (user_settings, defaults, "
                "current, servers_file, daemon, logging) to return "
                "only that part."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "description": "Optional single section to return.",
                    }
                },
            },
        },
        {
            "name": "system_info.list_servers",
            "description": (
                "List the MCP servers configured for this run and "
                "whether each one started successfully (running or "
                "failed, with the startup error when it failed)."
            ),
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "system_info.list_tools",
            "description": (
                "List every tool currently available to call — "
                "built-in workspace/system_info tools plus tools "
                "from all running MCP servers — with names and "
                "descriptions."
            ),
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "system_info.info",
            "description": (
                "Basic facts about this MCPeanut process: version, "
                "Python and platform, the provider and model in "
                "use right now, the resolved servers file, the "
                "configured MCP servers, and the total tool count."
            ),
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "system_info.list_providers",
            "description": (
                "List the model providers available in this "
                "environment (for example ollama and llama.cpp) "
                "and which one is current."
            ),
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "system_info.list_models",
            "description": (
                "List the models available from a provider "
                "(default: the current provider). For ollama this "
                "is every locally installed model; for llama.cpp "
                "it is the configured GGUF path, since llama.cpp "
                "serves one file at a time."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "provider": {
                        "type": "string",
                        "description": (
                            "Optional provider name, e.g. 'ollama' "
                            "or 'llama.cpp'. Defaults to the "
                            "current provider."
                        ),
                    }
                },
            },
        },
    ]

    handlers: dict[str, _Handler] = {
        "system_info.check_daemon_status": check_daemon_status,
        "system_info.get_config": get_config,
        "system_info.list_servers": list_servers,
        "system_info.list_tools": list_tools,
        "system_info.info": info,
        "system_info.list_providers": list_providers,
        "system_info.list_models": list_models,
    }

    mcp.register_local_tools("system_info", tools, handlers)

    _logger.info(
        "Registered built-in system_info tools.",
        extra={
            "event": "system_info_tools_registered",
            "tool_count": len(tools),
        },
    )
