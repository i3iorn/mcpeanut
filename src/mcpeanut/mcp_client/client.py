from __future__ import annotations

import json
import threading
from collections.abc import Callable
from importlib import metadata
from typing import Any

from ..logging import get_logger
from ..config import (
    RemoteServerConfig,
    ServerConfig,
    StdioServerConfig,
    TcpServerConfig,
)
from .tool_result import MCPToolResult
from .transport import HttpTransport, MCPTransport, StdioTransport, TCPTransport
from mcpeanut.output import output

_logger = get_logger("mcp_client")


def _client_version() -> str:
    """The version mcpeanut announces to MCP servers.

    Read from installed package metadata rather than hardcoded, so
    it can't drift from pyproject.toml the way the previous literal
    "1.0.0" did (while the package declared 0.1.0). Falls back to
    "0+unknown" when running from a source tree that was never
    installed, since a missing version must not break the handshake.
    """

    try:
        return metadata.version("mcpeanut")
    except metadata.PackageNotFoundError:
        return "0+unknown"


# ============================================================
# Config-type to transport factory
# ============================================================
#
# One builder per ServerConfig subtype. Adding a transport means
# adding one entry here (and a ServerConfig subtype to select
# it); nothing in MCPClient branches on which one arrived.
#

def _build_stdio_transport(config: StdioServerConfig) -> StdioTransport:
    return StdioTransport(
        command=config.command,
        args=config.args,
        cwd=config.cwd,
        timeout=config.timeout,
    )


def _build_http_transport(config: RemoteServerConfig) -> HttpTransport:
    return HttpTransport(
        url=config.url,
        headers=config.headers,
        timeout=config.timeout,
    )


def _build_tcp_transport(config: TcpServerConfig) -> TCPTransport:
    return TCPTransport(
        host=config.host,
        port=config.port,
        timeout=config.timeout,
    )


_TRANSPORT_BUILDERS: dict[
    type[ServerConfig],
    Callable[[Any], MCPTransport],
] = {
    StdioServerConfig: _build_stdio_transport,
    RemoteServerConfig: _build_http_transport,
    TcpServerConfig: _build_tcp_transport,
}


class MCPClient:

    def __init__(
        self,
        transport: MCPTransport,
        *,
        name: str = "default",
    ) -> None:

        self.transport = transport
        self.name = name

        self.request_id = 0
        self._id_lock = threading.Lock()

    # --------------------------------------------------------
    # Construction from config
    # --------------------------------------------------------

    @classmethod
    def from_config(cls, config: ServerConfig) -> MCPClient:
        """Build a client for a Stdio, Remote, or Tcp server config."""

        builder = _TRANSPORT_BUILDERS.get(type(config))

        if builder is None:
            raise TypeError(
                f"Unsupported server config type: {type(config)!r}"
            )

        return cls(
            builder(config),
            name=config.name,
        )

    # --------------------------------------------------------
    # Lifecycle
    # --------------------------------------------------------

    def start(self) -> None:
        """Start the underlying transport."""

        _logger.debug("Starting transport for server '%s'.", self.name)

        self.transport.start()

    def close(self, *, verbose: bool = True) -> None:
        """Stop the underlying transport.

        `verbose` is honoured here rather than left to
        output.verbosity()'s own gate: the CLI computes it
        deliberately (`mcp.close(verbose=args.verbosity > 0)`) to
        say whether shutdown chatter is wanted at all.
        """

        _logger.info(
            "Stopping MCP server '%s'",
            self.name,
            extra={"event": "mcp_client_close", "server_name": self.name, "next_to_close": self.transport.__class__.__name__},
        )

        if verbose:
            output.verbosity(1, f"Stopping MCP server '{self.name}'")

        try:
            self.transport.close()
        except Exception:
            _logger.exception(
                "Error when trying to close transport '%s'",
                self.transport.__class__.__name__,
            )

    # --------------------------------------------------------
    # JSON-RPC
    # --------------------------------------------------------

    def _next_id(self) -> int:
        with self._id_lock:
            self.request_id += 1
            return self.request_id

    def send_notification(
        self,
        method: str,
        params: dict[str, Any] | None = None,
    ) -> None:

        message: dict[str, Any] = {
            "jsonrpc": "2.0",
            "method": method,
        }

        if params is not None:
            message["params"] = params

        self.transport.send_notification(message)

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:

        request_id = self._next_id()

        message: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
        }

        if params is not None:
            message["params"] = params

        _logger.debug(
            "-> server=%s method=%s id=%s", self.name, method, request_id
        )

        response = self.transport.send_request(message)

        if "error" in response:

            _logger.error(
                "MCP JSON-RPC error: server=%s method=%s id=%s error=%s",
                self.name, method, request_id, response["error"],
            )

            raise RuntimeError(
                f"MCP JSON-RPC error from server '{self.name}':\n"
                + json.dumps(
                    response["error"],
                    indent=2,
                )
            )

        _logger.debug(
            "<- server=%s method=%s id=%s ok", self.name, method, request_id
        )

        return response

    # --------------------------------------------------------
    # MCP protocol
    # --------------------------------------------------------

    def initialize(self) -> dict[str, Any]:
        response = self.request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {
                    "name": "mcpeanut",
                    "version": _client_version(),
                },
            },
        )

        self.send_notification(
            "notifications/initialized"
        )

        return response

    def list_tools(self) -> list[dict[str, Any]]:
        response = self.request(
            "tools/list",
            {},
        )

        return (
            response
            .get("result", {})
            .get("tools", [])
        )

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> MCPToolResult:

        response = self.request(
            "tools/call",
            {
                "name": name,
                "arguments": arguments,
            },
        )

        return MCPToolResult.from_response(
            response
        )
