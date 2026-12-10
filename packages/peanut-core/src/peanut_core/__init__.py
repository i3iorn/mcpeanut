"""peanut_core: provider-neutral kernel (messages, stop, runtime context, tool types)."""
from .messages import (
    ASSISTANT_ROLE, SYSTEM_ROLE, TOOL_ROLE, USER_ROLE, ConversationMessage,
    NeutralToolCall, Role, assistant_message, tool_result_message, user_message,
)
from .runtime_context import render_runtime_context, runtime_context, with_runtime_context
from .stop import StopRequest, StopRequested
from .tool_call import ToolCall
from .tool_definition import ToolDefinition

__all__ = [
    "ASSISTANT_ROLE", "SYSTEM_ROLE", "TOOL_ROLE", "USER_ROLE",
    "ConversationMessage", "NeutralToolCall", "Role", "StopRequest",
    "StopRequested", "ToolCall", "ToolDefinition", "assistant_message",
    "render_runtime_context", "runtime_context", "tool_result_message",
    "user_message", "with_runtime_context",
]
