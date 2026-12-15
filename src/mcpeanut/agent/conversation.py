from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from peanut_core.messages import (
    TOOL_ROLE,
    USER_ROLE,
    ConversationMessage,
    NeutralToolCall,
    assistant_message,
    tool_result_message,
    user_message,
)
from mcpeanut.config import DEFAULT_MAX_MESSAGES, DEFAULT_MAX_SESSION_NOTES_CHARS, SYSTEM_PROMPT
from .message_validation import validate_message
from peanut_logging import get_logger


_logger = get_logger("agent.conversation")


@dataclass(frozen=True)
class ConversationLimits:
    """Limits used to prevent unbounded conversation growth.

    `max_messages` bounds message count; `max_tokens`, when set, bounds
    the estimated token footprint of the message list (plain character
    heuristic — deliberately cheap and provider-agnostic). Trimming is
    always done in whole-turn / whole tool-exchange units so a
    tool_call and its tool_result never get split apart.
    """

    max_messages: int = DEFAULT_MAX_MESSAGES
    max_tokens: int | None = None
    max_session_notes_chars: int = DEFAULT_MAX_SESSION_NOTES_CHARS

    def __post_init__(self) -> None:
        if self.max_messages < 1:
            raise ValueError("max_messages must be greater than zero.")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("max_tokens must be greater than zero.")
        if self.max_session_notes_chars < 0:
            raise ValueError(
                "max_session_notes_chars must not be negative."
            )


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
        self._note_lines: list[str] = []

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

        parts: list[str] = []
        if self._base_system_prompt:
            parts.append(self._base_system_prompt)
        if self._context:
            parts.extend(
                f"{key}: {value}" for key, value in self._context.items()
            )
        notes = self.session_notes
        if notes:
            parts.append(f"session_notes:\n{notes}")
        return "\n".join(parts)

    @property
    def session_notes(self) -> str:
        """Compact notes distilled from history dropped by trimming."""

        return "\n".join(self._note_lines)

    def _remember_dropped(self, dropped: list[dict[str, Any]]) -> None:
        max_chars = self.limits.max_session_notes_chars
        if not dropped or max_chars <= 0:
            return
        for message in dropped:
            line = _summarize_dropped_message(message)
            if line:
                self._note_lines.append(line)

        def total_chars() -> int:
            return sum(len(line) + 1 for line in self._note_lines)

        while self._note_lines and total_chars() > max_chars:
            if len(self._note_lines) == 1:
                line = self._note_lines[0]
                if max_chars > 1:
                    self._note_lines[0] = (
                        line[: max_chars - 1].rstrip() + "…"
                    )
                else:
                    self._note_lines = []
                break
            self._note_lines.pop(0)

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

    @property
    def estimated_tokens(self) -> int:
        return _estimate_tokens(self._messages)

    def trim_for_request(self, *, extra_tokens: int = 0) -> int:
        """Trim history so messages + system/tool overhead fit the budget.

        Token accounting used to consider only message content; system
        prompt context and offered tool schemas also consume the same
        window. Returns the number of messages removed.
        """

        before = len(self._messages)
        self._enforce_message_limit(extra_tokens=max(0, int(extra_tokens)))
        return before - len(self._messages)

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
        message = tool_result_message(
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
        self._note_lines = []

        _logger.info(
            "Conversation history cleared.",
            extra={
                "event": "conversation_history_cleared",
                "message_count": 0,
            },
        )

    def _enforce_message_limit(self, extra_tokens: int = 0) -> None:
        """Keep the conversation within its configured budgets.

        The oldest complete turn (or, inside a single long tool-using
        turn, the oldest assistant/tool exchange after the opening user
        message) is dropped first. Never splits an assistant tool_call
        from the tool messages answering it and never leaves a tool
        message at the front, which would make the conversation invalid
        for providers that enforce the call/result pairing.
        """

        removed_count = 0

        while True:
            over_count = len(self._messages) > self.limits.max_messages
            over_tokens = (
                self.limits.max_tokens is not None
                and _estimate_tokens(self._messages) + extra_tokens
                > self.limits.max_tokens
            )
            if not (over_count or over_tokens):
                break

            groups = _turn_groups(self._messages)
            if len(groups) > 1:
                first = groups[0]
                self._remember_dropped(self._messages[: len(first)])
                self._messages = self._messages[len(first):]
                removed_count += len(first)
                continue

            drop_result = _drop_oldest_exchange(self._messages)
            if drop_result is None:
                break
            trimmed, dropped = drop_result
            if len(trimmed) == len(self._messages):
                break
            self._remember_dropped(dropped)
            removed_count += len(self._messages) - len(trimmed)
            self._messages = trimmed

        if removed_count:
            _logger.warning(
                "Conversation history truncated.",
                extra={
                    "event": "conversation_truncated",
                    "removed_message_count": removed_count,
                    "message_count": len(self._messages),
                    "estimated_tokens": _estimate_tokens(self._messages),
                    "session_notes_chars": len(self.session_notes),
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


# ============================================================
# Trimming helpers
# ============================================================


def _turn_groups(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split messages into turns, each starting at a user message."""

    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == USER_ROLE and current:
            groups.append(current)
            current = []
        current.append(message)
    if current:
        groups.append(current)
    return groups


def estimate_text_tokens(text: str) -> int:
    """Cheap provider-agnostic token estimate for arbitrary text (~4 chars/token)."""

    if not text:
        return 0
    return len(str(text)) // 4 + 4


def estimate_tool_schema_tokens(tools: Sequence[Any]) -> int:
    """Estimate tokens consumed by offered tool definitions.

    Tool schemas are sent with every request even though they are not
    conversation messages; ignoring them made small-window models
    overflow before history trimming reacted.
    """

    total = 0
    for tool in tools or ():
        to_dict = getattr(tool, "to_dict", None)
        payload = to_dict() if callable(to_dict) else tool
        try:
            text = json.dumps(payload, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = repr(payload)
        total += estimate_text_tokens(text)
    return total


def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Cheap provider-agnostic token estimate (~4 chars per token)."""

    total = 0
    for message in messages:
        content = str(message.get("content") or "")
        tool_calls = message.get("tool_calls") or ()
        total += len(content) // 4 + 4
        if tool_calls:
            total += len(repr(tool_calls)) // 4
    return total


def _summarize_dropped_message(message: dict[str, Any]) -> str:
    role = message.get("role")
    content = " ".join(str(message.get("content") or "").split())

    if role == USER_ROLE:
        if not content:
            return ""
        return "User: " + _clip_compact(content, 180)

    if role == "assistant":
        parts: list[str] = []
        if content:
            parts.append("Assistant: " + _clip_compact(content, 180))
        tool_calls = message.get("tool_calls") or ()
        if tool_calls:
            call_parts = []
            for call in tool_calls:
                name = getattr(call, "name", None) or (
                    call.get("name") if isinstance(call, dict) else "tool"
                )
                arguments = getattr(call, "arguments", None)
                if arguments is None and isinstance(call, dict):
                    arguments = call.get("arguments")
                call_parts.append(
                    f"{name}({_clip_compact(json.dumps(arguments or {}, ensure_ascii=False), 90)})"
                )
            parts.append("Assistant tool call: " + ", ".join(call_parts))
        return " | ".join(parts)

    if role == "tool":
        name = message.get("name") or "tool"
        if not content:
            return ""
        return f"Tool {name}: " + _clip_compact(content, 160)

    return ""


def _clip_compact(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _drop_oldest_exchange(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Drop one complete oldest exchange, preserving a leading user turn.

    Returns ``(trimmed, dropped)``, or None when nothing safe can be
    dropped (one message left, or only the opening user message remains).
    """

    if len(messages) <= 1:
        return None

    head = [messages[0]] if messages[0].get("role") == USER_ROLE else []
    original_rest = messages[len(head):]
    rest = original_rest
    if not rest:
        return None

    first = rest[0]
    if first.get("role") == "assistant" and first.get("tool_calls"):
        # Drop the assistant tool-call turn plus every tool result
        # answering it as one atomic unit.
        cut = 1
        while cut < len(rest) and rest[cut].get("role") == TOOL_ROLE:
            cut += 1
        rest = rest[cut:]
    elif first.get("role") == TOOL_ROLE:
        cut = 0
        while cut < len(rest) and rest[cut].get("role") == TOOL_ROLE:
            cut += 1
        rest = rest[cut:]
    else:
        rest = rest[1:]

    if not head and rest:
        # A conversation without a leading user turn must still never
        # begin with a tool result.
        while rest and rest[0].get("role") == TOOL_ROLE:
            rest = rest[1:]

    trimmed = head + rest
    if trimmed == messages:
        return None
    if head:
        dropped = original_rest[: len(original_rest) - len(rest)]
    else:
        dropped = messages[: len(messages) - len(rest)]
    return trimmed, dropped
