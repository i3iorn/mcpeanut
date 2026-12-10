from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from peanut_core.messages import (
    ConversationMessage,
    NeutralToolCall,
    assistant_message,
)
from .helpers import _extract_message, _get_str
from .tool_call import mint_call_id, parse_tool_call


@dataclass(frozen=True, slots=True)
class OllamaMessage:
    """An assistant message returned by Ollama.

    Satisfies the ProviderMessage protocol. Tool calls are held
    in the neutral shape, already carrying the ids this adapter
    minted for them, so the runner loop never handles an
    Ollama-specific type.
    """

    role: str
    content: str
    tool_calls: tuple[NeutralToolCall, ...] = ()

    @classmethod
    def from_response(
        cls,
        response: Any,
    ) -> OllamaMessage:
        """Create a message from an Ollama response."""

        message = _extract_message(response)

        role = _get_str(message, "role") or "assistant"

        content = message.get("content", "")

        if content is None:
            content = ""

        if not isinstance(content, str):
            content = str(content)

        raw_tool_calls = message.get("tool_calls", [])

        if raw_tool_calls is None:
            raw_tool_calls = []

        if not isinstance(raw_tool_calls, list):
            raise RuntimeError("Ollama returned invalid tool calls.")

        tool_calls: list[NeutralToolCall] = []

        for index, raw_tool_call in enumerate(raw_tool_calls):

            try:
                tool_calls.append(
                    parse_tool_call(
                        raw_tool_call,
                        # Ollama sends no id; the adapter mints one so
                        # results can be correlated with their calls.
                        call_id=mint_call_id(index),
                    )
                )

            except ValueError as exc:
                raise RuntimeError(
                    f"Ollama returned malformed tool call at "
                    f"index {index}: {exc}"
                ) from exc

        return cls(
            role=role,
            content=content,
            tool_calls=tuple(tool_calls),
        )

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    @property
    def is_empty(self) -> bool:
        return not self.content.strip()

    def to_conversation_message(self) -> ConversationMessage:
        """Render this reply as a neutral conversation message."""

        return assistant_message(
            self.content,
            self.tool_calls,
        )
