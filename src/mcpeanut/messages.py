from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypedDict

# ============================================================
# Message roles
# ============================================================
#
# The four roles any provider-neutral message can carry. Owned
# here, with the message model, because roles are a property of
# the message format: the conversation, the validation rules, and
# the provider adapters all agree on them, and the one place they
# are defined is this module.
#

Role = Literal["system", "user", "assistant", "tool"]

SYSTEM_ROLE: Role = "system"
USER_ROLE: Role = "user"
ASSISTANT_ROLE: Role = "assistant"
TOOL_ROLE: Role = "tool"

# ============================================================
# Provider-neutral message model
# ============================================================
#
# These are the types that cross the provider seam. Nothing here
# may mention a provider by name: an adapter renders them onto
# its own wire format on the way out, and parses that format
# back into them on the way in.
#
# The shape deliberately keeps tool calls as a sibling of
# `content` rather than folding them into it. Ollama and
# OpenAI-compatible APIs reduce to exactly this; a provider that
# uses content blocks instead (Anthropic's tool_use /
# tool_result) composes them from these two fields at the wire
# boundary, which is where format divergence belongs.
#


@dataclass(frozen=True, slots=True)
class NeutralToolCall:
    """One tool invocation requested by a model.

    `id` correlates this call with the tool result that answers
    it. It is never empty: providers that supply an id on the
    wire (OpenAI, Anthropic) pass theirs through, and providers
    that omit one (Ollama) have their adapter mint one. The
    core never invents an id itself — doing so would push a
    provider quirk into provider-neutral code.
    """

    id: str
    name: str
    arguments: dict[str, Any]

    def __post_init__(self) -> None:

        if not self.id.strip():
            raise ValueError(
                "NeutralToolCall.id must not be empty; the "
                "provider adapter is responsible for minting one "
                "when the wire format omits it."
            )

        if not self.name.strip():
            raise ValueError(
                "NeutralToolCall.name must not be empty."
            )


class _BaseMessage(TypedDict):
    """The two fields every message carries."""

    role: Role
    content: str


class ConversationMessage(_BaseMessage, total=False):
    """One message in a provider-neutral conversation.

    The optional keys are role-specific:

    - `tool_calls` appears only on assistant messages, and only
      when the model asked for one or more tools.
    - `tool_call_id` and `name` appear only on tool messages,
      identifying which call the result answers and which tool
      produced it.

    They are optional rather than always-present so that a plain
    text turn serializes to the same two-key dict it always did.
    """

    tool_calls: tuple[NeutralToolCall, ...]
    tool_call_id: str
    name: str


# ============================================================
# Builders
# ============================================================
#
# Shared by Conversation and by the orchestration stages, which
# keep their own short-lived message lists. Shared builders, not
# a shared container — see Conversation's docstring.
#


def user_message(content: str) -> ConversationMessage:
    """Build a user message."""

    return {
        "role": USER_ROLE,
        "content": content,
    }


def assistant_message(
    content: str = "",
    tool_calls: tuple[NeutralToolCall, ...] = (),
) -> ConversationMessage:
    """Build an assistant message, with or without tool calls."""

    message: ConversationMessage = {
        "role": ASSISTANT_ROLE,
        "content": content,
    }

    if tool_calls:
        message["tool_calls"] = tuple(tool_calls)

    return message


def tool_result_message(
    content: str,
    *,
    tool_call_id: str,
    name: str = "",
) -> ConversationMessage:
    """Build a tool-result message answering one tool call."""

    message: ConversationMessage = {
        "role": TOOL_ROLE,
        "content": content,
        "tool_call_id": tool_call_id,
    }

    if name:
        message["name"] = name

    return message


__all__ = [
    "ASSISTANT_ROLE",
    "ConversationMessage",
    "NeutralToolCall",
    "Role",
    "SYSTEM_ROLE",
    "TOOL_ROLE",
    "USER_ROLE",
    "assistant_message",
    "tool_result_message",
    "user_message",
]