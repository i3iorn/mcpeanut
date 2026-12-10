"""llama.cpp provider adapter (see client.py / dialects.py)."""

from .client import LlamaCppClient, LlamaCppMessage
from .dialects import (
    _parse_python_tool_calls,
    _parse_tagged_tool_calls,
    _parse_template_tool_calls,
    _parse_tool_arguments,
    _recover_dialect_tool_calls,
)

__all__ = [
    "LlamaCppClient",
    "LlamaCppMessage",
    "_parse_python_tool_calls",
    "_parse_tagged_tool_calls",
    "_parse_template_tool_calls",
    "_parse_tool_arguments",
    "_recover_dialect_tool_calls",
]
