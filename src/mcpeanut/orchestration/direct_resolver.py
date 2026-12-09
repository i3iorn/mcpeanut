"""Deterministic single-tool shortcut.

Before paying for an LLM planner call, try to resolve the whole request
to one concrete tool call purely from the prompt text. This is only
attempted when the prompt mentions exactly one available tool and every
required argument of that tool can be derived from the prompt; anything
less certain falls back to the normal planner/tool-matcher pipeline.

Keeping this a separate, pure module means it is trivially testable and
adds no import cycle to the orchestrator.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from mcpeanut.tools import ToolCall, ToolDefinition

_MAX_TOOL_NAME = 200

_ARTICLES = {"the", "a", "an"}

_QUOTED = re.compile(r'"([^"]+)"|\'([^\']+)\'')


def _starts_with_tool(prompt: str, name: str) -> bool:
    """Return True when the tool name is the first token of ``prompt``
    (after stripping an optional leading article)."""
    if not name or len(name) > _MAX_TOOL_NAME:
        return False

    tokens = prompt.strip().split()
    if tokens and tokens[0].lower() in _ARTICLES:
        tokens = tokens[1:]
    return bool(tokens) and tokens[0] == name


def _mentions_tool(prompt: str, name: str) -> bool:
    """Return True when ``name`` appears as a standalone token in ``prompt``."""
    if not name or len(name) > _MAX_TOOL_NAME:
        return False

    return bool(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", prompt))


def _required_arguments(schema: dict) -> list[str]:
    """The ordered list of required argument names declared by a schema."""

    required = schema.get("required")
    if not isinstance(required, list):
        return []
    return [str(name) for name in required]


def _fill_arguments(schema: dict, prompt: str) -> dict | None:
    """Best-effort argument extraction for a required-argument tool.

    Returns an empty dict for a no-argument tool. Returns ``None`` when a
    required argument cannot be derived from the prompt, signalling the
    caller to fall back to the LLM planner rather than call the tool with
    a guessed value.
    """

    required = _required_arguments(schema)
    if not required:
        return {}

    quoted = [a or b for a, b in _QUOTED.findall(prompt)]

    if len(quoted) < len(required):
        return None

    return {name: quoted[index] for index, name in enumerate(required)}


def resolve_direct(
    prompt: str,
    tools: Sequence[ToolDefinition],
) -> ToolCall | None:
    """Resolve a prompt to a single tool call without an LLM, or None.

    Only fires when exactly one tool is named and all of its required
    arguments are derivable from the prompt. Every ambiguous or partial
    case returns ``None`` so the caller keeps the full planner pipeline.
    """

    if not prompt or not tools:
        return None

    starts = [tool for tool in tools if _starts_with_tool(prompt, tool.name)]
    if len(starts) != 1:
        return None

    tool = starts[0]
    other_mentioned = any(
        other.name != tool.name and _mentions_tool(prompt, other.name)
        for other in tools
    )
    if other_mentioned:
        return None

    arguments = _fill_arguments(tool.input_schema or {}, prompt)

    if arguments is None:
        return None

    return ToolCall(
        name=tool.name,
        arguments=arguments,
        id="",
    )
