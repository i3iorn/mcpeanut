from __future__ import annotations

from typing import Protocol, Any

from .tool_result import MCPToolResult


class MCPToolCaller(Protocol):
    """Anything capable of invoking MCP tools by name."""

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> MCPToolResult:
        ...
