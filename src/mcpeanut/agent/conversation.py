from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from mcpeanut.agent.config import TOOL_ROLE
from mcpeanut.agent.messages import (
    ConversationMessage,
    NeutralToolCall,
    assistant_message,
    tool_result_message,
    user_message,
)
from mcpeanut.config import DEFAULT_MAX_MESSAGES, SYSTEM_PROMPT
from .message_validation import validate_message
from mcpeanut.logging import get_logger


_logger = get_logger("runner-runner")


@dataclass(frozen=True)
class ConversationLimits:
    """Limits used to prevent unbounded conversation growth."""

    max_messages: int = DEFAULT_MAX_MESSAGES

    def __post_init__(self) -> None:
        if self.max_messages < 1:
            raise ValueError("max_messages must be greater than zero.")


class Conversation:
    """Provider-neutral conversation state maintained by an runner.

    The system prompt is held as state, not as `_messages[0]`.
    Providers disagree about where it goes — Ollama and
    OpenAI-compatible APIs want a leading system message,
    Anthropic wants a top-level `system` parameter — so the
    conversation hands it to the adapter separately and lets the
    adapter place it. Keeping it out of the message list also
    means the truncation budget is a plain tail slice, with no
    special case to preserve system turns.

    This class is for the runner loop, which is long-lived and
    has one system prompt. The orchestration stages keep their
    own short-lived lists instead, each with a different system
    prompt per stage; they share the builders in
    `mcpeanut.runner.messages` rather than this container.
    """

    def __init__(
        self,
        system_prompt: str = SYSTEM_PROMPT,
        *,
        limits: ConversationLimits | None = None,
    ) -> None:
        self._base_system_prompt = self._validate_text(
            system_prompt,
            field_name="system_prompt",
        )

        self.limits = limits or ConversationLimits()
        self._messages: list[ConversationMessage] = []
        self._context: dict[str, str] = {}

        _logger.debug(
            "Conversation object created.",
            extra={
                "event": "conversation_created",
                "message_limit": self.limits.max_messages,
            },
        )

    # --------------------------------------------------------
    # System prompt
    # --------------------------------------------------------

    @property
    def system_prompt(self) -> str:
        """The system prompt, including any context added so far."""

        if not self._context:
            return self._base_system_prompt

        return "\n".join(
            [self._base_system_prompt]
            + [f"{key}: {value}" for key, value in self._context.items()]
        )

    def add_context(self, context: Mapping[str, Any]) -> None:
        """Fold contextual metadata into the system prompt.

        Because the system prompt is carried out of band, context
        can be added at any point in a run rather than only
        before the first user turn. Adding the same key again
        replaces its previous value instead of appending a second
        line — a caller that refreshes context each turn (e.g. the
        current date) would otherwise accumulate one stale line per
        turn for the life of the conversation.
        """

        if not context:
            return

        for key, value in context.items():

            if not isinstance(key, str):
                raise TypeError("context keys must be strings.")

            if value is None:
                self._context.pop(key, None)
                continue

            self._context[key] = self._format_context_value(value)

    # --------------------------------------------------------
    # Messages
    # --------------------------------------------------------

    @property
    def messages(self) -> tuple[ConversationMessage, ...]:
        """An immutable snapshot of the conversation messages.

        Callers cannot mutate internal state through this
        property. The system prompt is not included; read it
        from `system_prompt`.
        """

        return tuple(self._messages)

    def add_message(self, message: ConversationMessage) -> None:
        """Append a validated message to the conversation."""

        validated = validate_message(message)
        role = validated["role"]

        if not self._messages and role == TOOL_ROLE:
            raise ValueError(
                "a tool message cannot be the first conversation message."
            )

        self._messages.append(validated)
        self._enforce_message_limit()

        _logger.debug(
            "Conversation message added.",
            extra={
                "event": "conversation_message_added",
                "role": role,
                "message_count": len(self._messages),
            },
        )

    # Retained as the older spelling of add_message.
    add = add_message

    def add_user(self, prompt: str) -> None:
        """Append a user message."""

        prompt = self._validate_text(prompt, field_name="prompt")

        self.add_message(user_message(prompt))

    def add_assistant(
        self,
        content: str = "",
        tool_calls: tuple[NeutralToolCall, ...] = (),
    ) -> None:
        """Append an assistant message.

        Content may be empty when the model replied with tool
        calls alone, which is how most models request a tool. It
        is only an error for both to be empty.
        """

        if not isinstance(content, str):
            raise TypeError("'content' must be a string.")

        content = content.strip()

        if not content and not tool_calls:
            raise ValueError(
                "an assistant message needs content, tool calls, or both."
            )

        self.add_message(assistant_message(content, tool_calls))

    def _build_tool_result_message(
        self,
        content: str,
        *,
        tool_call_id: str,
        name: str = "",
    ) -> ConversationMessage:
        return tool_result_message(
            content,
            tool_call_id=tool_call_id,
            name=name,
        )

    def add_tool_result(
        self,
        content: str,
        *,
        tool_call_id: str,
        name: str = "",
    ) -> None:
        """Append an already-serialized tool result.

        Serialization is intentionally handled outside
        Conversation; see `runner.tools.serialize`.

        `tool_call_id` correlates the result with the call that
        asked for it. Providers that require the correlation
        (OpenAI, Anthropic) cannot accept a tool result without
        it, so it is required here rather than optional.
        """

        validated_content = self._validate_text(content, field_name="content")
        validated_id = self._validate_text(
            tool_call_id,
            field_name="tool_call_id",
        )
        message = self._build_tool_result_message(
            validated_content,
            tool_call_id=validated_id,
            name=name,
        )
        self.add_message(message)

    # --------------------------------------------------------
    # State management
    # --------------------------------------------------------

    def clear_history(self) -> None:
        """Drop the message history, keeping the system prompt.

        Useful when the runner starts a fresh turn without
        reconstructing the Conversation object.
        """

        self._messages = []

        _logger.info(
            "Conversation history cleared.",
            extra={
                "event": "conversation_history_cleared",
                "message_count": 0,
            },
        )

    def _enforce_message_limit(self) -> None:
        """Keep the conversation within its configured budget.

        The oldest messages are dropped first. The system prompt
        is not a message, so nothing needs preserving here.
        """

        if len(self._messages) <= self.limits.max_messages:
            return

        removed_count = len(self._messages) - self.limits.max_messages

        self._messages = self._messages[-self.limits.max_messages:]

        _logger.warning(
            "Conversation history truncated.",
            extra={
                "event": "conversation_truncated",
                "removed_message_count": removed_count,
                "message_count": len(self._messages),
            },
        )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    @staticmethod
    def _validate_text(value: str, *, field_name: str) -> str:

        if not isinstance(value, str):
            raise TypeError(f"'{field_name}' must be a string.")

        value = value.strip()

        if not value:
            raise ValueError(f"'{field_name}' must not be empty.")

        return value

    @staticmethod
    def _format_context_value(value: Any) -> str:

        if isinstance(value, (dict, list, tuple, set)):
            return repr(value)

        return str(value)
