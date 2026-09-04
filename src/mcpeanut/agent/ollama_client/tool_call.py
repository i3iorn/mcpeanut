from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from .logging import ollama_logger

_logger = ollama_logger.getChild("tool_call")
_logger.setLevel(10)


@dataclass(frozen=True, slots=True)
class OllamaToolCall:
    """A tool call returned by Ollama."""

    name: str
    arguments: dict[str, Any]

    @classmethod
    def from_dict(
        cls,
        value: Any,
    ) -> OllamaToolCall:
        """Create a tool call from an Ollama dictionary."""

        _logger.debug(
            "Parsing tool call from Ollama.",
            extra={
                "event": "ollama_tool_call_parse_start",
                "raw_value_preview": str(value)[:200],
            },
        )

        # ------------------------------------------------------------
        # Validate top-level structure
        # ------------------------------------------------------------
        if not isinstance(value, dict):
            _logger.error(
                "Malformed tool call: not a dict.",
                extra={
                    "event": "ollama_tool_call_malformed",
                    "raw_value_preview": str(value)[:200],
                },
            )
            raise ValueError("Ollama returned a malformed tool call.")

        function = value.get("function")

        if not isinstance(function, dict):
            _logger.error(
                "Malformed tool call: missing 'function' object.",
                extra={
                    "event": "ollama_tool_call_missing_function",
                    "raw_value_preview": str(value)[:200],
                },
            )
            raise ValueError("Ollama returned a malformed tool call.")

        # ------------------------------------------------------------
        # Validate name
        # ------------------------------------------------------------
        name = function.get("name")

        if not isinstance(name, str):
            _logger.error(
                "Tool call missing valid name.",
                extra={
                    "event": "ollama_tool_call_missing_name",
                    "raw_function_preview": str(function)[:200],
                },
            )
            raise ValueError("Ollama returned a tool call without a valid tool name.")

        name = name.strip()

        if not name:
            _logger.error(
                "Tool call name is empty.",
                extra={
                    "event": "ollama_tool_call_empty_name",
                    "raw_function_preview": str(function)[:200],
                },
            )
            raise ValueError("Ollama returned a tool call without a valid tool name.")

        # ------------------------------------------------------------
        # Validate arguments
        # ------------------------------------------------------------
        arguments = function.get("arguments", {})

        if arguments is None:
            arguments = {}

        # JSON string → dict
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
                arguments = parsed

            except json.JSONDecodeError as exc:
                _logger.error(
                    "Invalid JSON in tool call arguments.",
                    extra={
                        "event": "ollama_tool_call_invalid_json",
                        "arguments_preview": arguments[:200],
                        "error": str(exc),
                    },
                )
                raise ValueError(
                    "Ollama returned invalid JSON for tool arguments."
                ) from exc

        if not isinstance(arguments, dict):
            _logger.error(
                "Tool call arguments are not a dict.",
                extra={
                    "event": "ollama_tool_call_invalid_arguments_type",
                    "arguments_preview": str(arguments)[:200],
                },
            )
            raise ValueError("Ollama returned tool arguments that are not an object.")

        # ------------------------------------------------------------
        # Success
        # ------------------------------------------------------------
        _logger.debug(
            "Tool call parsed successfully.",
            extra={
                "event": "ollama_tool_call_parsed",
                "tool_name": name,
                "argument_keys": list(arguments.keys()),
            },
        )

        return cls(
            name=name,
            arguments=arguments,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the tool call to Ollama format."""

        serialized = {
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            }
        }

        _logger.debug(
            "Serializing tool call.",
            extra={
                "event": "ollama_tool_call_serialized",
                "tool_name": self.name,
                "argument_keys": list(self.arguments.keys()),
                "serialized_preview": str(serialized)[:200],
            },
        )

        return serialized
