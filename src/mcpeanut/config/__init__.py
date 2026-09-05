from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

from . import _loader

# ============================================================
# Load mcpeanut.yaml once, at import time
# ============================================================
#
# This module is the single place mcpeanut's own configuration
# lives — every default below is read from config/mcpeanut.yaml
# (see that file for the authoritative values and comments).
# Nothing in this package hardcodes a default a second time.
#

_RAW = _loader.load_raw_config()

_LLM = _loader.section(_RAW, "llm")
_LLM_DEFAULT = _loader.section(_LLM, "default")
_LLM_PLANNER = _loader.section(_LLM, "planner")
_LLM_TOOL_MATCHER = _loader.section(_LLM, "tool_matcher")
_LLM_SYNTHESIZER = _loader.section(_LLM, "synthesizer")

_AGENT_LOOP = _loader.section(_RAW, "agent_loop")
_PIPELINE_SECTION = _loader.section(_RAW, "pipeline")
_TOOLS_SECTION = _loader.section(_RAW, "tools")
_DISPLAY = _loader.section(_RAW, "display")
_LOGGING_SECTION = _loader.section(_RAW, "logging")


def _require(section: dict[str, Any], key: str, section_name: str) -> Any:
    return _loader.require(section, key, section_name=section_name)


# ============================================================
# LLM / agent loop / display / system prompt
# ============================================================

DEFAULT_PROVIDER: str = _require(_LLM, "provider", "llm")

DEFAULT_MODEL: str = _require(_LLM_DEFAULT, "model", "llm.default")
DEFAULT_CONTEXT_LENGTH: int = _require(
    _LLM_DEFAULT, "context_length", "llm.default"
)
DEFAULT_MAX_OUTPUT_TOKENS: int = _require(
    _LLM_DEFAULT, "max_output_tokens", "llm.default"
)
DEFAULT_REQUEST_TIMEOUT: float = float(
    _require(_LLM, "request_timeout", "llm")
)

CLI_COLUMNS: int = _require(_DISPLAY, "columns", "display")
MIN_COLUMNS: int = _require(_DISPLAY, "min_columns", "display")
DEFAULT_MAX_ITERATIONS: int = _require(
    _AGENT_LOOP, "max_iterations", "agent_loop"
)
VERBOSITY: int = _require(_DISPLAY, "verbosity", "display")
SHOW_SPINNER: bool = _require(_DISPLAY, "spinner", "display")

SYSTEM_PROMPT: str = _require(_RAW, "system_prompt", "").strip()


# ============================================================
# Tool-call execution behavior
# ============================================================
#
# Shared by the plain agent loop and the orchestration
# pipeline: anything that goes through ToolExecutor or talks to
# an MCP server over stdio.
#

MCP_TOOL_CALL_TIMEOUT: float = float(
    _require(_TOOLS_SECTION, "call_timeout", "tools")
)
MAX_TOOL_RESULT_CHARS: int = _require(
    _TOOLS_SECTION, "max_result_chars", "tools"
)


# ============================================================
# Server configuration
# ============================================================
#
# mcpeanut can talk to more than one MCP server at once: some
# started locally as a subprocess (stdio transport), others
# reached over the network (HTTP transport). Each server is
# described by one of the dataclasses below; `MCPServerManager`
# (in mcp_client.py) turns a list of these into running,
# queryable connections.
#
# Unlike the rest of this module, server registration is
# deliberately NOT part of mcpeanut.yaml: it's per-deployment,
# often supplied by whoever wrote the MCP server itself, not a
# default mcpeanut ships with an opinion about. Point --servers-file
# at a JSON file of this shape (see load_server_configs below for
# the authoritative schema):
#
#   {
#     "servers": [
#       {"name": "local", "command": "python", "args": ["server.py"]},
#       {"type": "remote", "name": "search",
#        "url": "https://example.com/mcp",
#        "headers": {"Authorization": "Bearer ..."}},
#       {"type": "tcp", "name": "internal",
#        "host": "localhost", "port": 9000}
#     ]
#   }
#

@dataclass(frozen=True, slots=True)
class StdioServerConfig:
    """A local MCP server, launched as a subprocess."""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    cwd: str | None = None
    timeout: float = MCP_TOOL_CALL_TIMEOUT

    def __post_init__(self) -> None:

        if not self.name.strip():
            raise ValueError(
                "Stdio server config requires a non-empty name."
            )

        if not self.command.strip():
            raise ValueError(
                f"Stdio server '{self.name}' requires a command."
            )

        if self.timeout <= 0:
            raise ValueError(
                f"Stdio server '{self.name}' timeout must be "
                "greater than zero."
            )


@dataclass(frozen=True, slots=True)
class RemoteServerConfig:
    """A remote MCP server, reached over HTTP."""

    name: str
    url: str
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float = 30.0

    def __post_init__(self) -> None:

        if not self.name.strip():
            raise ValueError(
                "Remote server config requires a non-empty name."
            )

        if not self.url.strip():
            raise ValueError(
                f"Remote server '{self.name}' requires a url."
            )

        if self.timeout <= 0:
            raise ValueError(
                f"Remote server '{self.name}' timeout must be "
                "greater than zero."
            )


@dataclass(frozen=True, slots=True)
class TcpServerConfig:
    """
    A remote MCP server, reached over a raw line-delimited JSON-RPC
    TCP socket rather than HTTP.

    This is deliberately opt-in (`type: "tcp"`, never the default
    for `type: "remote"`): it is not one of MCP's own transports
    (stdio and Streamable HTTP), has no framing beyond one JSON
    object per line, and offers no place for auth headers the way
    `RemoteServerConfig` does. Use it only for a server you know
    speaks this exact framing.
    """

    name: str
    host: str
    port: int
    timeout: float = 30.0

    def __post_init__(self) -> None:

        if not self.name.strip():
            raise ValueError(
                "TCP server config requires a non-empty name."
            )

        if not self.host.strip():
            raise ValueError(
                f"TCP server '{self.name}' requires a host."
            )

        if not (0 < self.port < 65536):
            raise ValueError(
                f"TCP server '{self.name}' port must be between "
                "1 and 65535."
            )

        if self.timeout <= 0:
            raise ValueError(
                f"TCP server '{self.name}' timeout must be "
                "greater than zero."
            )


ServerConfig = Union[StdioServerConfig, RemoteServerConfig, TcpServerConfig]


def load_server_configs(path: str | Path) -> list[ServerConfig]:
    """Load a list of server configs from a JSON file.

    File shape:

        {
          "servers": [
            {
              "type": "stdio",
              "name": "filesystem",
              "command": "python",
              "args": ["mcp.py"],
              "cwd": "C:\\path\\to\\server"
            },
            {
              "type": "remote",
              "name": "search",
              "url": "https://example.com/mcp",
              "headers": {"Authorization": "Bearer ..."},
              "timeout": 30
            },
            {
              "type": "tcp",
              "name": "internal",
              "host": "localhost",
              "port": 9000,
              "timeout": 30
            }
          ]
        }

    "type" defaults to "stdio" when omitted. "tcp" is a
    deliberately narrow escape hatch (see TcpServerConfig) for a
    server that speaks raw line-delimited JSON-RPC over a plain
    socket rather than one of MCP's own transports; prefer
    "remote" unless you specifically need it.
    """

    file_path = Path(path)

    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(
            f"Unable to read servers file '{file_path}': {exc}"
        ) from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Servers file '{file_path}' is not valid JSON: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            f"Servers file '{file_path}' must contain a JSON object."
        )

    raw_servers = data.get("servers")

    if not isinstance(raw_servers, list):
        raise ValueError(
            f"Servers file '{file_path}' must contain a "
            "'servers' array."
        )

    return [
        _server_config_from_dict(entry, source=file_path)
        for entry in raw_servers
    ]


def _server_config_from_dict(
    entry: Any,
    *,
    source: Path,
) -> ServerConfig:

    if not isinstance(entry, dict):
        raise ValueError(
            f"Invalid server entry in '{source}': expected an object."
        )

    server_type = entry.get("type", "stdio")

    if server_type == "stdio":

        return StdioServerConfig(
            name=str(entry.get("name", "")),
            command=str(entry.get("command", "")),
            args=[str(a) for a in entry.get("args", [])],
            cwd=(
                str(entry["cwd"])
                if entry.get("cwd") is not None
                else None
            ),
            timeout=float(
                entry.get("timeout", MCP_TOOL_CALL_TIMEOUT)
            ),
        )

    if server_type == "remote":

        headers = entry.get("headers", {})

        if not isinstance(headers, dict):
            raise ValueError(
                f"Remote server '{entry.get('name')}' in '{source}' "
                "has invalid 'headers' (expected an object)."
            )

        return RemoteServerConfig(
            name=str(entry.get("name", "")),
            url=str(entry.get("url", "")),
            headers={str(k): str(v) for k, v in headers.items()},
            timeout=float(entry.get("timeout", 30.0)),
        )

    if server_type == "tcp":

        return TcpServerConfig(
            name=str(entry.get("name", "")),
            host=str(entry.get("host", "")),
            port=int(entry.get("port", 0)),
            timeout=float(entry.get("timeout", 30.0)),
        )

    raise ValueError(
        f"Unknown server type '{server_type}' for server "
        f"'{entry.get('name')}' in '{source}'. "
        "Expected 'stdio', 'remote', or 'tcp'."
    )


# ============================================================
# Orchestration structured logging
# ============================================================

@dataclass(frozen=True, slots=True)
class LoggingConfig:
    """
    Configuration for app-wide structured file logging (see
    logging/) — always active, not just in --orchestrate mode.

    This is for after-the-fact investigation only — it never
    prints to the terminal. Real-time terminal progress is
    controlled separately, by -v/-vv/-vvv (see Verbosity in
    output/verbosity.py).
    """

    log_file: str | None = _require(_LOGGING_SECTION, "log_file", "logging")
    log_format: str = _require(_LOGGING_SECTION, "log_format", "logging")
    log_level: str = _require(_LOGGING_SECTION, "log_level", "logging")
    max_bytes: int = _require(_LOGGING_SECTION, "max_bytes", "logging")
    backup_count: int = _require(
        _LOGGING_SECTION, "backup_count", "logging"
    )

    def __post_init__(self) -> None:

        valid_formats = {"json", "text"}

        if self.log_format not in valid_formats:
            raise ValueError(
                f"log_format must be one of {sorted(valid_formats)}, "
                f"got {self.log_format!r}."
            )

        if self.log_level.upper() not in _VALID_LOG_LEVELS:
            raise ValueError(
                f"log_level must be one of {sorted(_VALID_LOG_LEVELS)}, "
                f"got {self.log_level!r}."
            )

        if self.max_bytes <= 0:
            raise ValueError(
                "max_bytes must be greater than zero."
            )

        if self.backup_count < 0:
            raise ValueError(
                "backup_count cannot be negative."
            )


_VALID_LOG_LEVELS = {
    "DEBUG",
    "INFO",
    "WARNING",
    "ERROR",
    "CRITICAL",
}


# ============================================================
# Orchestration pipeline
# ============================================================
#
# Every knob the orchestration harness exposes (Part 2 of
# multi-stage orchestration pipeline). Model/token
# settings come from mcpeanut.yaml's "llm.planner" /
# "llm.tool_matcher" / "llm.synthesizer" sections; control-flow
# settings (retries, replans, parallelism) come from its
# "pipeline" section.
#

@dataclass(frozen=True, slots=True)
class OrchestrationConfig:
    """Runtime configuration for the multi-model orchestration pipeline."""

    planner_model: str = _require(
        _LLM_PLANNER, "model", "llm.planner"
    )
    tool_matcher_model: str = _require(
        _LLM_TOOL_MATCHER, "model", "llm.tool_matcher"
    )
    synthesizer_model: str = _require(
        _LLM_SYNTHESIZER, "model", "llm.synthesizer"
    )

    planner_context_length: int = _require(
        _LLM_PLANNER, "context_length", "llm.planner"
    )
    tool_matcher_context_length: int = _require(
        _LLM_TOOL_MATCHER, "context_length", "llm.tool_matcher"
    )
    synthesizer_context_length: int = _require(
        _LLM_SYNTHESIZER, "context_length", "llm.synthesizer"
    )

    planner_max_output_tokens: int = _require(
        _LLM_PLANNER, "max_output_tokens", "llm.planner"
    )
    tool_matcher_max_output_tokens: int = _require(
        _LLM_TOOL_MATCHER, "max_output_tokens", "llm.tool_matcher"
    )
    synthesizer_max_output_tokens: int = _require(
        _LLM_SYNTHESIZER, "max_output_tokens", "llm.synthesizer"
    )

    max_plan_steps: int = _require(
        _PIPELINE_SECTION, "max_plan_steps", "pipeline"
    )
    max_planner_retries: int = _require(
        _PIPELINE_SECTION, "max_planner_retries", "pipeline"
    )

    max_step_retries: int = _require(
        _PIPELINE_SECTION, "max_step_retries", "pipeline"
    )

    max_replans: int = _require(
        _PIPELINE_SECTION, "max_replans", "pipeline"
    )

    context_max_chars: int = _require(
        _PIPELINE_SECTION, "context_max_chars", "pipeline"
    )

    parallel_workers: int = _require(
        _PIPELINE_SECTION, "parallel_workers", "pipeline"
    )

    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:

        if self.max_plan_steps <= 0:
            raise ValueError(
                "max_plan_steps must be greater than zero."
            )

        if self.max_planner_retries < 0:
            raise ValueError(
                "max_planner_retries cannot be negative."
            )

        if self.max_step_retries < 0:
            raise ValueError(
                "max_step_retries cannot be negative."
            )

        if self.max_replans < 0:
            raise ValueError(
                "max_replans cannot be negative."
            )

        if self.context_max_chars <= 0:
            raise ValueError(
                "context_max_chars must be greater than zero."
            )

        if self.parallel_workers <= 0:
            raise ValueError(
                "parallel_workers must be greater than zero."
            )

        for name, value in (
            ("planner_context_length", self.planner_context_length),
            (
                "tool_matcher_context_length",
                self.tool_matcher_context_length,
            ),
            (
                "synthesizer_context_length",
                self.synthesizer_context_length,
            ),
            ("planner_max_output_tokens", self.planner_max_output_tokens),
            (
                "tool_matcher_max_output_tokens",
                self.tool_matcher_max_output_tokens,
            ),
            (
                "synthesizer_max_output_tokens",
                self.synthesizer_max_output_tokens,
            ),
        ):

            if value <= 0:
                raise ValueError(
                    f"{name} must be greater than zero."
                )

    def resolved_planner_model(self, default_model: str) -> str:
        return self.planner_model or default_model

    def resolved_tool_matcher_model(self, default_model: str) -> str:
        return self.tool_matcher_model or default_model

    def resolved_synthesizer_model(self, default_model: str) -> str:
        return self.synthesizer_model or default_model


# Provider construction deliberately does NOT live here. Every
# provider adapter imports this module (e.g. OllamaConfig reads
# DEFAULT_REQUEST_TIMEOUT), so a factory here that imports the
# adapters would be a circular import. It lives in
# mcpeanut.agent.providers instead; this module owns only the
# `llm.provider` string, as DEFAULT_PROVIDER above.


__all__ = [
    "DEFAULT_PROVIDER",
    "DEFAULT_MODEL",
    "DEFAULT_CONTEXT_LENGTH",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_REQUEST_TIMEOUT",
    "CLI_COLUMNS",
    "MIN_COLUMNS",
    "VERBOSITY",
    "SHOW_SPINNER",
    "DEFAULT_MAX_ITERATIONS",
    "SYSTEM_PROMPT",
    "MCP_TOOL_CALL_TIMEOUT",
    "MAX_TOOL_RESULT_CHARS",
    "StdioServerConfig",
    "RemoteServerConfig",
    "TcpServerConfig",
    "ServerConfig",
    "load_server_configs",
    "LoggingConfig",
    "OrchestrationConfig",
]
