from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from peanut_core.tools import ToolDefinition


def to_ollama_tools(
    tools: Iterable[ToolDefinition],
) -> list[dict[str, Any]]:
    """Render neutral tool definitions into Ollama's tool schema.

    Ollama accepts the OpenAI-style function envelope. Keeping
    this here rather than on ToolDefinition means the shared
    tool model never has to know which providers exist.
    """

    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            },
        }
        for tool in tools
    ]


__all__ = ["to_ollama_tools"]
