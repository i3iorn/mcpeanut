from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """A tool exposed to the language model."""

    name: str
    description: str
    input_schema: dict[str, Any]
    # MCP readOnlyHint annotation: safe to cache/replay within one run.
    read_only: bool = False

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

        annotations = tool.get("annotations")
        read_only = bool(
            annotations.get("readOnlyHint")
            if isinstance(annotations, dict)
            else False
        )

        return cls(
            name=name,
            description=description,
            input_schema=input_schema,
            read_only=read_only,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert this tool to a provider-neutral dictionary.

        Rendering a tool into a particular provider's schema is
        that provider adapter's job — see, for Ollama,
        `peanut_providers.ollama.tools.to_ollama_tools`.
        """

        payload = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
        if self.read_only:
            payload["read_only"] = True
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolDefinition":
        """Recreate a tool from its neutral `to_dict()` form.

        The inverse of `to_dict()`: anything written with one wire
        back out with the other. Kept on ToolDefinition so the
        neutral format has a single owner — callers (the eval
        dataset loader, a future `--tools` import) read recorded
        tool definitions back through the same shape that produced
        them instead of reaching into the fields themselves.
        """

        if not isinstance(data, dict):
            raise ValueError("a tool definition must be an object")

        name = data.get("name")

        if not name:
            raise ValueError("a tool definition has no name")

        name = str(name).strip()

        if not name:
            raise ValueError("a tool definition has an empty name")

        description = data.get("description", "")

        if not isinstance(description, str):
            description = str(description)

        input_schema = data.get("input_schema") or {}

        if not isinstance(input_schema, dict):
            input_schema = {}

        return cls(
            name=name,
            description=description,
            input_schema=input_schema,
            read_only=bool(data.get("read_only", False)),
        )
