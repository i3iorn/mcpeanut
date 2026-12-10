"""Result formatters for tool results, errors, JSON data, and
structured application output.

Each formatter takes structured data and returns a string ready
for terminal display, using colors and components from the
presentation package.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

from .colors import BRIGHT_RED, BRIGHT_GREEN, BRIGHT_YELLOW, BRIGHT_CYAN, ColorTheme, DEFAULT_THEME, Style, styled
from .components import Panel, Table, Column, ProgressBar
from .text import TerminalText
from .style import ROUNDED


class ToolResultLike(Protocol):
    """Structural shape of a tool result the formatter can render.

    Decouples presentation from any MCP client type: peanut_mcp's
    ``MCPToolResult`` satisfies this protocol, as would any other
    result object with these attributes.
    """

    @property
    def is_error(self) -> bool: ...

    @property
    def error_message(self) -> str | None: ...

    @property
    def text(self) -> str: ...


class ResultFormatter:
    """Formats tool results, errors, and structured data for
    terminal display.
    """

    def __init__(
        self,
        text: TerminalText,
        theme: ColorTheme | None = None,
    ) -> None:
        self.text = text
        self.theme = theme or DEFAULT_THEME

    # ------------------------------------------------------------------
    # Tool results
    # ------------------------------------------------------------------

    def tool_result(
        self,
        result: ToolResultLike,
        *,
        width: int,
        tool_name: str | None = None,
    ) -> str:
        """Format a single tool result for display."""

        if tool_name:
            title = f"Tool: {tool_name}"
        else:
            title = "Tool Result"

        if result.is_error:
            return self._error_panel(
                result.error_message or "The tool call failed.",
                title=title,
                width=width,
            )

        text_content = result.text.strip()
        if not text_content:
            return self._info_panel(
                "(no output)",
                title=title,
                width=width,
            )

        # Try to detect JSON content for pretty printing
        if text_content.startswith("{") or text_content.startswith("["):
            try:
                parsed = json.loads(text_content)
                return self._json_panel(
                    parsed,
                    title=title,
                    width=width,
                )
            except (json.JSONDecodeError, ValueError):
                pass

        return self._text_panel(
            text_content,
            title=title,
            width=width,
        )

    def tool_results(
        self,
        results: list[tuple[str, ToolResultLike]],
        *,
        width: int,
    ) -> str:
        """Format multiple tool results as a table summary followed
        by detail panels.

        Returns a single string with a summary table and individual
        result sections.
        """
        if not results:
            return self._info_panel(
                "No tool results.",
                width=width,
            )

        # Summary table
        table = Table(
            columns=[
                Column(header="Tool", width=20),
                Column(header="Status", width=10),
                Column(header="Output", width=None),
            ],
            text=self.text,
            theme=self.theme,
            style=ROUNDED,
        )

        rows = []
        for name, result in results:
            status = "error" if result.is_error else "ok"
            status_styled = (
                styled(status, fg=BRIGHT_RED, bold=True, theme=self.theme)
                if result.is_error
                else styled(status, fg=BRIGHT_GREEN, bold=True, theme=self.theme)
            )
            preview = result.text[:60].replace("\n", " ")
            rows.append([name, status_styled, preview])

        summary = table.render(rows, width=width)

        # Detail panels
        details = []
        for name, result in results:
            details.append(
                self.tool_result(result, width=width, tool_name=name)
            )

        return "\n\n".join([summary] + details)

    # ------------------------------------------------------------------
    # Errors
    # ------------------------------------------------------------------

    def error(
        self,
        message: str,
        *,
        width: int,
        title: str = "Error",
    ) -> str:
        return self._error_panel(message, title=title, width=width)

    def warning(
        self,
        message: str,
        *,
        width: int,
        title: str = "Warning",
    ) -> str:
        return self._warning_panel(message, title=title, width=width)

    def info(
        self,
        message: str,
        *,
        width: int,
        title: str = "Info",
    ) -> str:
        return self._info_panel(message, title=title, width=width)

    def success(
        self,
        message: str,
        *,
        width: int,
        title: str = "Success",
    ) -> str:
        return self._success_panel(message, title=title, width=width)

    # ------------------------------------------------------------------
    # JSON / structured data
    # ------------------------------------------------------------------

    def json(
        self,
        data: Any,
        *,
        width: int,
        title: str | None = None,
    ) -> str:
        """Format arbitrary JSON-serializable data with syntax
        highlighting."""
        try:
            text = json.dumps(data, indent=2, ensure_ascii=False)
        except (TypeError, ValueError):
            text = str(data)

        return self._code_panel(text, title=title, width=width)

    def key_value(
        self,
        items: list[tuple[str, str]],
        *,
        width: int,
        title: str | None = None,
    ) -> str:
        """Format a list of (key, value) pairs as a two-column
        table."""
        table = Table(
            columns=[
                Column(header="Key", width=None, style=Style(fg=BRIGHT_CYAN)),
                Column(header="Value", width=None),
            ],
            text=self.text,
            theme=self.theme,
            style=ROUNDED,
        )

        rows = [[k, v] for k, v in items]
        return table.render(rows, width=width)

    # ------------------------------------------------------------------
    # Progress
    # ------------------------------------------------------------------

    def progress(
        self,
        *,
        total: int,
        completed: int,
        label: str | None = None,
        width: int = 40,
    ) -> str:
        bar = ProgressBar(
            total=total,
            width=width,
            completed=completed,
            theme=self.theme,
            label=label,
        )
        return bar.render()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _error_panel(
        self,
        message: str,
        *,
        title: str,
        width: int,
    ) -> str:
        lines = self.text.wrap(message, width - 8)
        panel = Panel(
            self.text,
            theme=self.theme,
            style=ROUNDED,
            title=title,
            border_style=Style(fg=BRIGHT_RED, bold=True),
        )
        return panel.render(lines, width=width)

    def _warning_panel(
        self,
        message: str,
        *,
        title: str,
        width: int,
    ) -> str:
        lines = self.text.wrap(message, width - 8)
        panel = Panel(
            self.text,
            theme=self.theme,
            style=ROUNDED,
            title=title,
            border_style=Style(fg=BRIGHT_YELLOW, bold=True),
        )
        return panel.render(lines, width=width)

    def _info_panel(
        self,
        message: str,
        *,
        title: str,
        width: int,
    ) -> str:
        lines = self.text.wrap(message, width - 8)
        panel = Panel(
            self.text,
            theme=self.theme,
            style=ROUNDED,
            title=title,
            border_style=Style(fg=BRIGHT_CYAN),
        )
        return panel.render(lines, width=width)

    def _success_panel(
        self,
        message: str,
        *,
        title: str,
        width: int,
    ) -> str:
        lines = self.text.wrap(message, width - 8)
        panel = Panel(
            self.text,
            theme=self.theme,
            style=ROUNDED,
            title=title,
            border_style=Style(fg=BRIGHT_GREEN, bold=True),
        )
        return panel.render(lines, width=width)

    def _text_panel(
        self,
        text_content: str,
        *,
        title: str,
        width: int,
    ) -> str:
        lines = self.text.wrap(text_content, width - 8)
        panel = Panel(
            self.text,
            theme=self.theme,
            style=ROUNDED,
            title=title,
        )
        return panel.render(lines, width=width)

    def _json_panel(
        self,
        data: Any,
        *,
        title: str,
        width: int,
    ) -> str:
        text_content = json.dumps(data, indent=2, ensure_ascii=False)
        lines = self.text.wrap(text_content, width - 8)
        panel = Panel(
            self.text,
            theme=self.theme,
            style=ROUNDED,
            title=title,
            border_style=Style(fg=BRIGHT_YELLOW),
        )
        return panel.render(lines, width=width)

    def _code_panel(
        self,
        text_content: str,
        *,
        title: str | None,
        width: int,
    ) -> str:
        lines = self.text.wrap(text_content, width - 8)
        panel = Panel(
            self.text,
            theme=self.theme,
            style=ROUNDED,
            title=title,
        )
        return panel.render(lines, width=width)
