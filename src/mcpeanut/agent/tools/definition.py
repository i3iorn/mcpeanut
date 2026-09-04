from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """A tool exposed to the language model."""

    name: str
    description: str
    input_schema: dict[str, Any]

    @classmethod
    def from_mcp(
        cls,
        tool: dict[str, Any],
    ) -> ToolDefinition | None:
        """Create a tool definition from an MCP tool."""

        name = tool.get("name")

        if not isinstance(name, str):
            return None

        name = name.strip()

        if not name:
            return None

        description = tool.get(
            "description",
            "",
        )

        if not isinstance(description, str):
            description = str(description)

        input_schema = tool.get(
            "inputSchema",
            {
                "type": "object",
                "properties": {},
            },
        )

        if not isinstance(input_schema, dict):
            input_schema = {
                "type": "object",
                "properties": {},
            }

        return cls(
            name=name,
            description=description,
            input_schema=input_schema,
        )

    def to_ollama(self) -> dict[str, Any]:
        """Convert this tool to Ollama's tool format."""

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }
