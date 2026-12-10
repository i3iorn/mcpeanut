from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union

from urlps import parse_url

#: Default per-call timeout (seconds) for a server config that does
#: not specify one. Applications with their own config (mcpeanut
#: reads ``tools.call_timeout`` from mcpeanut.yaml) pass their value
#: explicitly when building configs / loading a servers file.
DEFAULT_TOOL_CALL_TIMEOUT = 60.0


@dataclass(frozen=True, slots=True)
class StdioServerConfig:
    """A local MCP server, launched as a subprocess."""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    cwd: str | None = None
    timeout: float = DEFAULT_TOOL_CALL_TIMEOUT

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Stdio server config requires a non-empty name.")
        if not self.command.strip():
            raise ValueError(f"Stdio server '{self.name}' requires a command.")
        if self.timeout <= 0:
            raise ValueError(
                f"Stdio server '{self.name}' timeout must be greater than zero."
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
            raise ValueError("Remote server config requires a non-empty name.")
        if not self.url.strip():
            raise ValueError(f"Remote server '{self.name}' requires a url.")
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
                f"Remote server '{self.name}' timeout must be greater than zero."
            )


@dataclass(frozen=True, slots=True)
class TcpServerConfig:
    """A remote MCP server over a raw line-delimited JSON-RPC TCP socket.

    Deliberately opt-in: not one of MCP's own transports (stdio and
    Streamable HTTP), no auth headers. Use only for a server speaking
    exactly this framing.
    """

    name: str
    host: str
    port: int
    timeout: float = 30.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("TCP server config requires a non-empty name.")
        if not self.host.strip():
            raise ValueError(f"TCP server '{self.name}' requires a host.")
        if not (0 < self.port < 65536):
            raise ValueError(
                f"TCP server '{self.name}' port must be between 1 and 65535."
            )
        if self.timeout <= 0:
            raise ValueError(
                f"TCP server '{self.name}' timeout must be greater than zero."
            )


ServerConfig = Union[StdioServerConfig, RemoteServerConfig, TcpServerConfig]

__all__ = [
    "DEFAULT_TOOL_CALL_TIMEOUT",
    "RemoteServerConfig",
    "ServerConfig",
    "StdioServerConfig",
    "TcpServerConfig",
]
