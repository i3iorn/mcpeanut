from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .helpers import _extract_message, _get_str
from .tool_call import OllamaToolCall
from ...protocols import ConversationMessage


@dataclass(frozen=True, slots=True)
class OllamaMessage:
    """An assistant message returned by Ollama."""

    role: str
    content: str
    tool_calls: tuple[OllamaToolCall, ...] = ()

    @classmethod
    def from_response(
        cls,
        response: Any,
    ) -> OllamaMessage:
        """Create a message from an Ollama response."""

        message = _extract_message(
            response
        )

        role = _get_str(
            message,
            "role",
        ) or "assistant"

        content = message.get(
            "content",
            "",
        )

        if content is None:
            content = ""

        if not isinstance(
            content,
            str,
        ):
            content = str(content)

        raw_tool_calls = message.get(
            "tool_calls",
            [],
        )

        if raw_tool_calls is None:
            raw_tool_calls = []

        if not isinstance(
            raw_tool_calls,
            list,
        ):
            raise RuntimeError(
                "Ollama returned invalid tool calls."
            )

        tool_calls: list[OllamaToolCall] = []

        for index, raw_tool_call in enumerate(
            raw_tool_calls
        ):

            try:

                tool_calls.append(
                    OllamaToolCall.from_dict(
                        raw_tool_call
                    )
                )

            except ValueError as exc:

                raise RuntimeError(
                    f"Ollama returned malformed "
                    f"tool call at index {index}: "
                    f"{exc}"
                ) from exc

        return cls(
            role=role,
            content=content,
            tool_calls=tuple(
                tool_calls
            ),
        )

    @property
    def has_tool_calls(
        self,
    ) -> bool:
        return bool(
            self.tool_calls
        )

    @property
    def is_empty(
        self,
    ) -> bool:
        return not self.content.strip()

    def to_dict(
        self,
    ) -> dict[str, Any]:
        """Convert the message to a dictionary."""

        result: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
        }

        if self.tool_calls:

            result["tool_calls"] = [
                call.to_dict()
                for call in self.tool_calls
            ]

        return result

    def to_conversation_message(
            message: OllamaMessage,
    ) -> ConversationMessage:
        data = message.to_dict()

        return {
            "role": data["role"],
            "content": data.get("content", ""),
        }
