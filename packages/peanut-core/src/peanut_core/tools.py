"""Neutral tool types shared across the provider/MCP seam."""
from .tool_call import ToolCall
from .tool_definition import ToolDefinition

__all__ = ["ToolCall", "ToolDefinition"]
