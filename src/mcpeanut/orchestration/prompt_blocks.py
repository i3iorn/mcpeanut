"""Role-separated prompt construction for the orchestration stages.

The stages share one discipline: instructions and reference data
live in the system prompt, the thing the model must act on lives
in its own user message, and anything that merely *informs* the
action — the user's overall request while working on one step,
earlier steps' tool outputs, a previous failed attempt — is
wrapped in a delimited block naming its source.

That discipline exists because the alternative — several kinds
of text concatenated into one user message — is exactly what
small models confuse: tool output read as a user instruction, a
background request re-attempted instead of the current step, a
session-history transcript whose fake ``User:``/``Assistant:``
lines look like real turns. Delimiters plus attribution (which
step, which tool, which status) give the model the boundaries
the role system cannot express for material that is not a turn
of its own.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from typing import Any

from peanut_core.messages import ConversationMessage
from peanut_core.tools import ToolDefinition


def delimited_block(
    tag: str,
    content: str,
    *,
    attrs: dict[str, str] | None = None,
) -> str:
    """Wrap ``content`` in ``<tag attrs>…</tag>`` on its own lines.

    Attribute values are escaped; a literal closing tag inside the
    content is broken up so embedded text cannot terminate the
    block early and impersonate following structure.
    """

    attr_text = "".join(
        f' {key}="{html.escape(str(value), quote=True)}"'
        for key, value in (attrs or {}).items()
    )
    body = content.strip().replace(f"</{tag}>", f"</{tag} >")
    return f"<{tag}{attr_text}>\n{body}\n</{tag}>"


def tool_catalog_lines(
    tools: Sequence[ToolDefinition],
    *,
    max_description_chars: int = 160,
) -> str:
    """Render tools as ``- name: description`` lines for a system
    prompt.

    One line per tool with whitespace collapsed: the planner reads
    this as reference data, and a 28-tool JSON array repeated the
    keys ``name``/``description`` 28 times while burying the actual
    text in punctuation a small model has to parse past. Long MCP
    descriptions are clipped so small-context models spend their
    window on the task instead of boilerplate.
    """

    lines = []
    for tool in tools:
        description = " ".join(str(tool.description).split())
        if (
            max_description_chars > 0
            and len(description) > max_description_chars
        ):
            description = (
                description[: max_description_chars - 1].rstrip() + "…"
            )
        lines.append(f"- {tool.name}: {description}")
    return "\n".join(lines) if lines else "(no tools available)"


def result_tool_name(result: Any) -> str:
    """The tool that produced a step result's output, or ``"none"``.

    Walks attempts newest-first: a step may have failed validation
    with one tool before succeeding with another, and the output
    being rendered came from the *successful* (last) proposal.
    ``"none"`` marks steps answered directly in prose.
    """

    for attempt in reversed(getattr(result, "attempts", ()) or ()):
        name = getattr(getattr(attempt, "proposal", None), "name", None)
        if name:
            return str(name)
    return "none"


def format_messages_for_log(messages: Sequence[ConversationMessage]) -> str:
    """Render a message list as a role-labeled transcript.

    For the ``-vvv`` prompt logs, whose whole point is showing the
    model (and the operator) which role each piece of context was
    sent in — the thing a bare ``messages[-1]`` dump hides.
    """

    lines: list[str] = []

    for message in messages:
        role = message["role"]
        content = message["content"]
        tool_calls = message.get("tool_calls") or ()

        if role == "tool":
            name = message.get("name") or "unknown"
            call_id = message.get("tool_call_id") or "?"
            lines.append(f"[tool:{name} answers {call_id}] {content}")
        elif tool_calls:
            rendered_calls = ", ".join(
                f"{call.name}({call.arguments!r})" for call in tool_calls
            )
            prefix = f"[assistant → {rendered_calls}]"
            lines.append(f"{prefix} {content}".rstrip())
        else:
            lines.append(f"[{role}] {content}")

    return "\n".join(lines)
