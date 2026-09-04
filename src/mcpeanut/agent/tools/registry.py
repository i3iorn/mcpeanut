from __future__ import annotations

from typing import Any, Iterator

from .definition import ToolDefinition


class ToolRegistry:
    """Registry of tools available to the agent."""

    def __init__(
        self,
        tools: list[ToolDefinition] | None = None,
    ) -> None:

        self._tools: dict[str, ToolDefinition] = {}

        if tools:
            for tool in tools:
                self.register(tool)

    @classmethod
    def from_mcp(
        cls,
        mcp_tools: list[dict[str, Any]],
    ) -> ToolRegistry:
        """Create a registry from MCP tool definitions."""

        registry = cls()

        for raw_tool in mcp_tools:

            tool = ToolDefinition.from_mcp(
                raw_tool
            )

            if tool is None:
                continue

            registry.register(tool)

        return registry

    def register(
        self,
        tool: ToolDefinition,
    ) -> None:
        """Register a tool."""

        self._tools[tool.name] = tool

    def get(
        self,
        name: str,
    ) -> ToolDefinition | None:
        """Return a tool by name."""

        return self._tools.get(name)

    def require(
        self,
        name: str,
    ) -> ToolDefinition:
        """Return a tool or raise an error."""

        tool = self.get(name)

        if tool is None:
            raise KeyError(
                f"Unknown MCP tool: {name}"
            )

        return tool

    def contains(
        self,
        name: str,
    ) -> bool:
        return name in self._tools

    def to_dicts(
        self,
    ) -> list[dict[str, Any]]:
        """Convert all registered tools to neutral dictionaries."""

        return [
            tool.to_dict()
            for tool in self._tools.values()
        ]

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self) -> Iterator[ToolDefinition]:
        return iter(
            self._tools.values()
        )
