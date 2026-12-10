from __future__ import annotations

from typing import Any

from peanut_core.messages import (
    ASSISTANT_ROLE,
    SYSTEM_ROLE,
    TOOL_ROLE,
    USER_ROLE,
    ConversationMessage,
)

# ============================================================
# Conversation message validation
# ============================================================
#
# The rules a message must satisfy before it can enter a
# Conversation: a known role, string content, and the pairing
# constraints providers enforce (only assistant turns carry tool
# calls; a tool result must name the call it answers).
#
# Kept apart from Conversation itself because these are rules
# about the message *format*, independent of any conversation's
# state — and because they are the part most likely to grow as
# more providers are supported.
#

def _validate_role(role: str) -> None:
    if role == SYSTEM_ROLE:
        raise ValueError(
            "system content is carried out of band; set it via the "
            "system_prompt argument or add_context(), not as a message."
        )
    if role not in {USER_ROLE, ASSISTANT_ROLE, TOOL_ROLE}:
        raise ValueError(
            "message role must be one of: 'user', 'assistant', 'tool'."
        )


def _validate_content(content: Any) -> str:
    if not isinstance(content, str):
        raise TypeError("message content must be a string.")
    stripped = content.strip()
    return stripped


def validate_message(message: ConversationMessage) -> ConversationMessage:

    if not isinstance(message, dict):
        raise TypeError("message must be a dictionary.")

    role = message.get("role")
    _validate_role(role)

    content_raw = message.get("content")
    content = _validate_content(content_raw)

    tool_calls = message.get("tool_calls", ())

    # Only an assistant turn requesting tools may be textless.
    if not content and not (role == ASSISTANT_ROLE and tool_calls):
        raise ValueError("message content must not be empty.")

    validated: ConversationMessage = {
        "role": role,
        "content": content,
    }

    if tool_calls:

        if role != ASSISTANT_ROLE:
            raise ValueError(
                "only assistant messages may carry tool calls."
            )

        validated["tool_calls"] = tuple(tool_calls)

    tool_call_id = message.get("tool_call_id")

    if tool_call_id is not None:

        if role != TOOL_ROLE:
            raise ValueError(
                "only tool messages may carry a tool_call_id."
            )

        validated["tool_call_id"] = tool_call_id

    elif role == TOOL_ROLE:
        raise ValueError(
            "a tool message must carry the tool_call_id it answers."
        )

    name = message.get("name")

    if name:
        validated["name"] = name

    return validated
