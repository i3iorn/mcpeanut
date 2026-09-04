from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A tool invocation requested by the model."""

    name: str
    arguments: dict[str, Any]

    @classmethod
    def from_ollama(
        cls,
        tool_call: dict[str, Any],
    ) -> ToolCall:
        """Create a ToolCall from an Ollama tool call."""

        if not isinstance(tool_call, dict):
            raise ValueError(
                "The model returned a malformed tool call."
            )

        function = tool_call.get(
            "function"
        )

        if not isinstance(function, dict):
            raise ValueError(
                "The model returned a malformed tool call."
            )

        name = function.get(
            "name"
        )

        if not isinstance(name, str):
            raise ValueError(
                "The model returned a tool call "
                "without a valid tool name."
            )

        name = name.strip()

        if not name:
            raise ValueError(
                "The model returned a tool call "
                "without a valid tool name."
            )

        arguments = function.get(
            "arguments",
            {},
        )

        if arguments is None:
            arguments = {}

        if isinstance(arguments, str):

            try:
                arguments = json.loads(
                    arguments
                )

            except json.JSONDecodeError as exc:

                raise ValueError(
                    "The model returned invalid JSON "
                    "for tool arguments."
                ) from exc

        if not isinstance(arguments, dict):
            raise ValueError(
                "The model returned tool arguments "
                "that are not an object."
            )

        return cls(
            name=name,
            arguments=arguments,
        )

    @property
    def signature(self) -> str:
        """Return a stable identity for this tool call."""

        return json.dumps(
            {
                "name": self.name,
                "arguments": self.arguments,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
