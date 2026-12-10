from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from .layout import Box
from .text import TerminalText
from .types import Command, Tool


_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)

# A JSON span shorter than this is ordinary prose that happens to
# contain braces, not a payload worth restructuring.
_JSON_MIN_CHARS = 80
# Failed raw_decode attempts before giving up on a message, so a
# brace-heavy code dump cannot turn extraction quadratic.
_JSON_MAX_ATTEMPTS = 8
_DESCRIPTION_MAX_CHARS = 72


def _extract_json(text: str) -> tuple[str, Any, str] | None:
    """Split ``text`` around its first substantial JSON value.

    Returns ``(prefix, value, suffix)`` for the first ``{``/``[``
    span that parses as JSON and spans at least
    ``_JSON_MIN_CHARS``, or ``None`` when the message carries no
    such payload (the overwhelmingly common case).
    """

    decoder = json.JSONDecoder()
    attempts = 0

    for index, char in enumerate(text):
        if char not in "{[":
            continue

        attempts += 1
        if attempts > _JSON_MAX_ATTEMPTS:
            return None

        try:
            value, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue

        if end >= _JSON_MIN_CHARS:
            return text[:index], value, text[index + end:]

    return None


def _render_json_lines(value: Any) -> list[str]:
    """Render a decoded JSON value as scannable lines.

    A list of named objects (the shape of every tool/manifest
    listing) becomes one truncated line per item instead of a
    pretty-printed tree hundreds of lines tall; anything else is
    ordinary indent-2 JSON.
    """

    if (
        isinstance(value, list)
        and value
        and all(isinstance(item, dict) and "name" in item for item in value)
    ):
        lines = [f"[{len(value)} items]"]

        for item in value:
            description = " ".join(str(item.get("description") or "").split())
            if len(description) > _DESCRIPTION_MAX_CHARS:
                cut = description[: _DESCRIPTION_MAX_CHARS - 1]
                if " " in cut:
                    cut = cut.rsplit(" ", 1)[0]
                description = cut.rstrip() + "…"
            suffix = f" — {description}" if description else ""
            lines.append(f"- {item['name']}{suffix}")

        return lines

    return json.dumps(value, indent=2, ensure_ascii=False).splitlines()


def _split_thinking(text: str) -> tuple[list[str], str]:
    """Extract ``<think>...</think>`` blocks from ``text``.

    Returns ``(thinking_blocks, final_output)`` where each thinking block
    is stripped of outer whitespace and ``final_output`` has all thinking
    blocks removed.
    """
    blocks: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            blocks.append(inner)
        return ""

    final_output = _THINK_BLOCK_RE.sub(_collect, text).strip()
    return blocks, final_output


class PeanutWidgets:
    """Build MCPeanut-specific terminal components."""

    def __init__(
        self,
        text: TerminalText,
        box: Box,
    ):
        self.text = text
        self.box = box

    def response(
        self,
        response: str,
        *,
        width: int,
    ) -> str:
        content_width = width - 4

        # The model's answer can echo back arbitrary content from a
        # tool result — including from an MCP server outside our
        # control — so it's stripped of terminal control sequences
        # here rather than trusted like mcpeanut's own generated
        # text. Without this, a tool result containing e.g. an OSC
        # title-bar sequence or a screen-clear could be replayed
        # into the user's terminal verbatim.
        response = self.text.strip_ansi(response)
        thinking_blocks, final_output = _split_thinking(response)

        rendered_boxes: list[str] = []

        if thinking_blocks:
            thinking_text = "\n\n".join(thinking_blocks)
            thinking_lines = self.text.wrap(thinking_text, content_width)
            rendered_boxes.append(
                "\n".join(
                    self.box.render(
                        thinking_lines,
                        width=width,
                        title="Thinking",
                    )
                )
            )

        if final_output or not thinking_blocks:
            lines = self.text.wrap(
                final_output if thinking_blocks else response,
                content_width,
            )
            rendered_boxes.append(
                "\n".join(
                    self.box.render(
                        lines,
                        width=width,
                        title="MCPeanut",
                    )
                )
            )

        return "\n\n".join(rendered_boxes)

    def banner(
        self,
        *,
        model: str,
        tools: Sequence[Tool],
        width: int,
        provider: str | None = None,
        context_length: int | None = None,
        max_output_tokens: int | None = None,
        commands: Sequence[str] = (),
    ) -> str:
        inner = width - 4

        lines: list[str] = [
            "",
            self.text.center("MCPeanut", inner),
            self.text.center(
                f"Tiny {provider} + MCP runner" if provider else "Tiny Ollama + MCP runner",
                inner,
            ),
            "",
        ]

        if provider:
            lines.append(f"Provider    {provider}")

        lines.append(f"Model       {model}")

        if context_length is not None:
            lines.append(
                f"Context     {context_length:,} tokens"
            )

        if max_output_tokens is not None:
            lines.append(
                f"Output      {max_output_tokens:,} tokens"
            )

        lines.extend(
            [
                f"MCP tools   {len(tools)}",
                "",
                "Type a request and press Enter.",
            ]
        )

        lines = self._wrap_lines(lines, inner)

        if commands:
            # Wrapped continuations align under the first command
            # rather than restarting flush at the box edge, where a
            # mid-list break reads as a separate unlabeled row.
            label = "Commands: "
            lines.extend(
                self.text.wrap(
                    label + "  ".join(commands),
                    inner,
                    subsequent_indent=" " * len(label),
                )
            )

        return "\n".join(
            self.box.render(
                lines,
                width=width,
            )
        )

    def tools(
        self,
        tools: Sequence[Tool],
        *,
        width: int,
    ) -> str:
        inner = width - 4

        if not tools:
            return "\n".join(
                self.box.render(
                    ["No MCP tools available."],
                    width=width,
                    title="Tools",
                )
            )

        lines: list[str] = []

        for index, tool in enumerate(tools, start=1):
            # Tool name/description come from whatever MCP server
            # advertised them — outside our control — so they're
            # stripped of terminal control sequences the same way
            # response() strips the model's answer.
            name = self.text.strip_ansi(tool.name) if tool.name else ""

            lines.append(
                f"{index}. {name or '<unknown>'}"
            )

            if tool.description:
                lines.extend(
                    self.text.wrap(
                        self.text.strip_ansi(tool.description),
                        inner - 3,
                        indent="   ",
                        subsequent_indent="   ",
                    )
                )

            if index != len(tools):
                lines.append("")

        return "\n".join(
            self.box.render(
                lines,
                width=width,
                title=f"MCP Tools ({len(tools)})",
            )
        )

    def help(
        self,
        commands: Sequence[Command],
        *,
        width: int,
    ) -> str:
        inner = width - 4
        lines: list[str] = []

        for command in commands:
            aliases = ", ".join(command.aliases)

            heading = command.name

            if aliases:
                heading += f" (aliases: {aliases})"

            lines.append(heading)

            lines.extend(
                self.text.wrap(
                    command.description,
                    inner - 2,
                    indent="  ",
                    subsequent_indent="  ",
                )
            )

            lines.append("")

        if lines:
            lines.pop()

        return "\n".join(
            self.box.render(
                lines or [""],
                width=width,
                title="Commands",
            )
        )

    def verbose(
        self,
        message: str,
        *,
        level: int,
        width: int,
        max_lines: int = 32,
    ) -> str:
        """Render one diagnostic (``-v``) message.

        The marker encodes the level (``v``/``vv``/``vvv``, right-
        justified in a 3-char field) and every line — including
        wrapped continuations and later physical lines of a
        multi-line message — is hung under the message text, so a
        block of verbose output stays scannable instead of bleeding
        edge to edge like a raw ``print`` would.

        A substantial JSON payload embedded in the message (the
        planner/tool listings are the usual source) is restructured
        before wrapping — named-item lists become one line per item,
        other values become indent-2 JSON — and the whole block is
        elided past ``max_lines`` with a count of what was dropped,
        so one prompt dump cannot bury the rest of the transcript.

        The message is stripped of terminal control sequences first:
        callers interpolate tool results, arguments, and context
        text that originate outside our control, exactly like
        :meth:`response` treats the model's answer.
        """

        marker = ("v" * max(0, level)).rjust(3)
        gutter = marker + " "
        indent = " " * len(gutter)

        cleaned = self.text.strip_ansi(message)

        extracted = _extract_json(cleaned)
        if extracted is not None:
            prefix, value, suffix = extracted
            parts: list[str] = []
            head = prefix.rstrip()
            if head:
                parts.append(head)
            parts.extend(_render_json_lines(value))
            tail = suffix.strip()
            if tail:
                parts.append(tail)
            cleaned = "\n".join(parts)

        lines = self.text.wrap(
            cleaned,
            max(1, width - len(gutter)),
            indent=indent,
            subsequent_indent=indent,
        )

        if lines:
            first = lines[0]
            content = first[len(indent):] if first.startswith(indent) else first
            lines[0] = (gutter + content).rstrip() if not content else gutter + content

        # A single unbreakable token (hash, URL, base64) survives
        # wrapping longer than the terminal; cut it explicitly.
        if width > 1:
            lines = [
                line
                if self.text.width(line) <= width
                else self.text.truncate(line, width - 1) + "…"
                for line in lines
            ]

        if max_lines > 0 and len(lines) > max_lines:
            dropped = lines[max_lines - 1:]
            hidden_chars = sum(self.text.width(line) for line in dropped)
            lines = lines[: max_lines - 1] + [
                indent
                + f"… elided {len(dropped)} line(s) (~{hidden_chars} chars)"
            ]

        return "\n".join(lines)

    def feedback_prompt(self, *, width: int, tags: Sequence[str] | None = None) -> str:
        lines = ["Rate: <rating> [#tag ...]  (Ctrl+C = skip)"]
        if tags:
            lines.append(f"Tags: {', '.join(tags)}")
        lines.append("Example: 5 #correct")
        return "\n".join(
            self.box.render(
                lines,
                width=width,
                title="Feedback",
            )
        )

    def _wrap_lines(
        self,
        lines: Sequence[str],
        width: int,
    ) -> list[str]:
        result: list[str] = []

        for line in lines:
            if not line:
                result.append("")
                continue

            result.extend(
                self.text.wrap(line, width)
            )

        return result
