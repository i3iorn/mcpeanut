from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

from .runtime import MCP_TOOL_CALL_TIMEOUT
from ..logging import get_logger
from urlps import parse_url

_logger = get_logger("config.servers")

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

        try:
            parsed = parse_url(self.url)
            if not parsed.host:
                raise ValueError("URL has no host")
        except Exception as exc:
            raise ValueError(
                f"Remote server '{self.name}' has invalid URL "
                f"'{self.url}': {exc}"
            ) from exc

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

    _logger.debug(
        "Loading servers file.",
        extra={"event": "servers_file_load_started", "path": str(file_path)},
    )

    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:

        _logger.error(
            "Unable to read servers file.",
            extra={
                "event": "servers_file_read_failed",
                "path": str(file_path),
                "error": str(exc),
            },
        )

        raise ValueError(
            f"Unable to read servers file '{file_path}': {exc}"
        ) from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:

        _logger.error(
            "Servers file is not valid JSON.",
            extra={
                "event": "servers_file_parse_failed",
                "path": str(file_path),
                "error": str(exc),
            },
        )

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

    configs = [
        _server_config_from_dict(entry, source=file_path)
        for entry in raw_servers
    ]

    _logger.info(
        "Loaded servers file.",
        extra={
            "event": "servers_file_loaded",
            "path": str(file_path),
            "server_count": len(configs),
            "server_names": [config.name for config in configs],
        },
    )

    return configs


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


