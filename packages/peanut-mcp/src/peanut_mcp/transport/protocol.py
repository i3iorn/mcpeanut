from __future__ import annotations

from typing import Protocol, Any


class MCPTransport(Protocol):
    """Moves JSON-RPC messages to and from one MCP server."""

    def start(self) -> None:
        ...

    def close(self) -> None:
        ...

    def send_notification(
        self,
        message: dict[str, Any],
    ) -> None:
        ...

    def send_request(
        self,
        message: dict[str, Any],
    ) -> dict[str, Any]:
        """Send a request and return its matching JSON-RPC response."""
        ...
