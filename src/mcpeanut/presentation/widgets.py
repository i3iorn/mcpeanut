from __future__ import annotations

from collections.abc import Sequence

from .layout import Box
from .text import TerminalText
from .types import Command, Tool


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

        lines = self.text.wrap(
            response,
            content_width,
        )

        return "\n".join(
            self.box.render(
                lines,
                width=width,
                title="MCPeanut",
            )
        )

    def banner(
        self,
        *,
        model: str,
        tools: Sequence[Tool],
        width: int,
        context_length: int | None = None,
        max_output_tokens: int | None = None,
        commands: Sequence[str] = (),
    ) -> str:
        inner = width - 4

        lines: list[str] = [
            "",
            self.text.center("MCPeanut", inner),
            self.text.center(
                "Tiny Ollama + MCP runner",
                inner,
            ),
            "",
            f"Model       {model}",
        ]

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

        if commands:
            lines.append(
                "Commands: " + "  ".join(commands)
            )

        lines = self._wrap_lines(lines, inner)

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

    def feedback_prompt(self, *, width: int, tags: Sequence[str] | None = None) -> str:
        inner = width - 4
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
