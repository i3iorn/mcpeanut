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

    def to_dict(self) -> dict[str, Any]:
        """Convert this tool to a provider-neutral dictionary.

        Rendering a tool into a particular provider's schema is
        that provider adapter's job — see, for Ollama,
        `runner.providers.ollama_client.tools.to_ollama_tools`.
        """

        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
