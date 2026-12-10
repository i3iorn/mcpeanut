from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from peanut_mcp import RemoteServerConfig, ServerConfig, StdioServerConfig, TcpServerConfig
from peanut_logging import get_logger

from .runtime import MCP_TOOL_CALL_TIMEOUT

_logger = get_logger("config.servers")

# Server config types live in peanut_mcp; this module is mcpeanut's
# policy layer over them: it loads a --servers-file JSON document
# and stamps stdio configs with the timeout from mcpeanut.yaml
# (``tools.call_timeout``) when the file does not specify one.
# The file shape is documented on load_server_configs below.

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


