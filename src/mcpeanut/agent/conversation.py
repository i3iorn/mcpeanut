from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from mcpeanut.agent.config import SYSTEM_ROLE, USER_ROLE, TOOL_ROLE, ASSISTANT_ROLE
from mcpeanut.agent.protocols import ConversationMessage
from mcpeanut.config import SYSTEM_PROMPT
from mcpeanut.logging import get_logger


_logger = get_logger("agent-runner")



@dataclass(frozen=True)
class ConversationLimits:
    """
    Limits used to prevent unbounded conversation growth.

    max_messages counts non-system messages. System messages are always
    retained.
    """

    max_messages: int = 100

    def __post_init__(self) -> None:
        if self.max_messages < 1:
            raise ValueError("max_messages must be greater than zero.")


class Conversation:
    """Provider-neutral conversation state maintained by an agent."""

    def __init__(
        self,
        system_prompt: str = SYSTEM_PROMPT,
        *,
        limits: ConversationLimits | None = None,
    ) -> None:
        system_prompt = self._validate_text(
            system_prompt,
            field_name="system_prompt",
        )

        self.system_prompt = system_prompt
        self.limits = limits or ConversationLimits()
        self._messages: list[ConversationMessage] = []

        _logger.debug(
            "Conversation object created.",
            extra={
                "event": "conversation_created",
                "message_limit": self.limits.max_messages,
            },
        )

    # --------------------------------------------------------
    # Lifecycle
    # --------------------------------------------------------

    def reset(self, prompt: str) -> None:
        """Start a new conversation with the supplied user prompt."""

        prompt = self._validate_text(prompt, field_name="prompt")

        self._messages = [
            {
                "role": SYSTEM_ROLE,
                "content": self.system_prompt,
            },
            {
                "role": USER_ROLE,
                "content": prompt,
            },
        ]

        _logger.info(
            "Conversation reset.",
            extra={
                "event": "conversation_reset",
                "message_count": len(self._messages),
            },
        )

    # --------------------------------------------------------
    # Messages
    # --------------------------------------------------------

    @property
    def messages(self) -> tuple[ConversationMessage, ...]:
        """
        Return an immutable snapshot of the conversation messages.

        Callers cannot mutate internal conversation state through this
        property.
        """

        return tuple(self._messages)

    def add(self, message: ConversationMessage) -> None:
        """
        Append a validated message to the conversation.

        System messages may only be added before the first non-system
        message. This prevents system/context messages from being inserted
        into the middle of an existing conversation.
        """

        validated = self._validate_message(message)
        role = validated["role"]

        if role == SYSTEM_ROLE and self._has_non_system_message():
            raise ValueError(
                "system messages must be added before the conversation starts."
            )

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

    def add_user(self, prompt: str) -> None:
        """Append a user message."""

        prompt = self._validate_text(prompt, field_name="prompt")

        self.add(
            {
                "role": USER_ROLE,
                "content": prompt,
            }
        )

    def add_assistant(self, content: str) -> None:
        """Append an assistant message."""

        content = self._validate_text(content, field_name="content")

        self.add(
            {
                "role": ASSISTANT_ROLE,
                "content": content,
            }
        )

    def add_tool_result(self, content: str) -> None:
        """
        Append an already-serialized tool result.

        Serialization is intentionally handled outside Conversation.
        """

        content = self._validate_text(content, field_name="content")

        self.add(
            {
                "role": TOOL_ROLE,
                "content": content,
            }
        )

    def add_context(self, context: Mapping[str, Any]) -> None:
        """
        Add contextual metadata to the system prompt.

        Context is represented as a system message and therefore must be
        added before the first user/assistant/tool message.
        """

        if not context:
            return

        lines: list[str] = []

        for key, value in context.items():
            if value is None:
                continue

            if not isinstance(key, str):
                raise TypeError("context keys must be strings.")

            lines.append(f"{key}: {self._format_context_value(value)}")

        if not lines:
            return

        self.add(
            {
                "role": SYSTEM_ROLE,
                "content": "\n".join(lines),
            }
        )

    # --------------------------------------------------------
    # State management
    # --------------------------------------------------------

    def clear_history(self) -> None:
        """
        Remove conversation history while retaining the system prompt.

        This is useful when the agent needs to start a fresh turn without
        reconstructing the Conversation object.
        """

        self._messages = [
            {
                "role": SYSTEM_ROLE,
                "content": self.system_prompt,
            }
        ]

        _logger.info(
            "Conversation history cleared.",
            extra={
                "event": "conversation_history_cleared",
                "message_count": len(self._messages),
            },
        )

    def _enforce_message_limit(self) -> None:
        """
        Keep the conversation within its configured message budget.

        System messages are always retained. The oldest non-system messages
        are removed first.
        """

        system_messages = [
            message
            for message in self._messages
            if message["role"] == SYSTEM_ROLE
        ]

        non_system_messages = [
            message
            for message in self._messages
            if message["role"] != SYSTEM_ROLE
        ]

        if len(non_system_messages) <= self.limits.max_messages:
            return

        removed_count = (
            len(non_system_messages) - self.limits.max_messages
        )

        self._messages = (
            system_messages
            + non_system_messages[-self.limits.max_messages :]
        )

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

    @classmethod
    def _validate_message(
        cls,
        message: ConversationMessage,
    ) -> ConversationMessage:
        if not isinstance(message, dict):
            raise TypeError("message must be a dictionary.")

        role = message.get("role")
        content = message.get("content")

        if role not in {
            SYSTEM_ROLE,
            USER_ROLE,
            ASSISTANT_ROLE,
            TOOL_ROLE,
        }:
            raise ValueError(
                "message role must be one of: "
                "'system', 'user', 'assistant', 'tool'."
            )

        if not isinstance(content, str):
            raise TypeError("message content must be a string.")

        content = cls._validate_text(
            content,
            field_name="message content",
        )

        return {
            "role": role,
            "content": content,
        }

    @staticmethod
    def _validate_text(value: str, *, field_name: str) -> str:
        if not isinstance(value, str):
            raise TypeError(f"'{field_name}' must be a string.")

        value = value.strip()

        if not value:
            raise ValueError(f"'{field_name}' must not be empty.")

        return value

    def _has_non_system_message(self) -> bool:
        return any(
            message["role"] != SYSTEM_ROLE
            for message in self._messages
        )

    @staticmethod
    def _format_context_value(value: Any) -> str:
        if isinstance(value, (dict, list, tuple, set)):
            return repr(value)

        return str(value)
