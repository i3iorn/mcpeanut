from __future__ import annotations

from typing import Any, Iterable, Iterator

from peanut_core.tools import ToolDefinition
from peanut_logging import get_logger

_logger = get_logger("runner.tools.registry")


class ToolRegistry:
    """Registry of tools available to the runner."""

    def __init__(
        self,
        tools: list[ToolDefinition] | None = None,
    ) -> None:

        self._tools: dict[str, ToolDefinition] = {}

        if tools:
            for tool in tools:
                self.register(tool)

    @property
    def tools(self) -> dict[str, ToolDefinition]:
        return self._tools

    @property
    def definitions(self) -> tuple[ToolDefinition, ...]:
        """Every tool, in registration order.

        The read-only face of the registry: consumers that only
        want to display or hand tools to a provider use this
        rather than reaching into the backing dict, which stays
        private to the registry's own operations.
        """

        return tuple(self._tools.values())

    @classmethod
    def from_mcp(
        cls,
        mcp_tools: list[dict[str, Any]],
    ) -> ToolRegistry:
        """Create a registry from MCP tool definitions."""

        registry = cls()
        skipped = 0

        for raw_tool in mcp_tools:

            tool = ToolDefinition.from_mcp(
                raw_tool
            )

            if tool is None:
                skipped += 1
                continue

            registry.register(tool)

        _logger.info(
            "Built tool registry from MCP tool definitions.",
            extra={
                "event": "tool_registry_built_from_mcp",
                "tool_count": len(registry),
                "tool_names": sorted(registry._tools),
                "skipped_count": skipped,
            },
        )

        return registry

    def register(
        self,
        tool: ToolDefinition,
    ) -> None:
        """Register a tool."""

        if tool.name in self._tools:
            _logger.debug(
                "Overwriting an already-registered tool.",
                extra={
                    "event": "tool_registry_overwrite",
                    "tool_name": tool.name,
                },
            )

        self._tools[tool.name] = tool

    def replace_all(
        self,
        definitions: Iterable[ToolDefinition],
    ) -> None:
        """Replace every registered tool with ``definitions``, in place.

        In-place matters: several long-lived holders (the agent's
        executor, the orchestrator, the interactive command handler)
        all reference the one startup registry object. Swapping in a
        freshly built registry leaves those holders pointing at the
        stale one — a reloaded server's tools then never appear in
        e.g. ``/tools`` even though the runner itself can call them.
        Mutating the existing dict keeps every holder current.
        """

        self._tools.clear()
        for tool in definitions:
            self.register(tool)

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
