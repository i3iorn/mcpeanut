"""Rich terminal components built on top of Box, TerminalText, and Style.

Components are stateless renderers: they take content and return
formatted strings.  They are designed to be composed — a Panel can
contain a Table, a Table cell can contain styled text, etc.

All components accept an optional `theme` for color; when the theme
has color disabled, output is plain text with no ANSI escapes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .colors import (
    BLUE,
    BRIGHT_BLACK,
    BRIGHT_WHITE,
    ColorTheme,
    DEFAULT_THEME,
    Style,
)
from .layout import Align
from .style import BorderStyle, ROUNDED
from .text import TerminalText


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------


class Panel:
    """A bordered container with optional title, padding, and
    content alignment.

    More flexible than Box: supports padding, content width
    clamping, and per-side border styles.
    """

    def __init__(
        self,
        text: TerminalText,
        *,
        style: BorderStyle = ROUNDED,
        theme: ColorTheme | None = None,
        padding: tuple[int, int, int, int] = (1, 1, 1, 1),
        title: str | None = None,
        title_align: Align = "left",
        border_style: Style | None = None,
    ) -> None:
        self.text = text
        self.border = style
        self.theme = theme or DEFAULT_THEME
        self.padding = padding  # top, right, bottom, left
        self.title = title
        self.title_align = title_align
        self.border_style = border_style or Style(fg=BLUE)

    def render(
        self,
        content: Sequence[str],
        *,
        width: int,
    ) -> str:
        if width < 8:
            raise ValueError("Panel width must be at least 8")

        top, right, bottom, left = self.padding
        inner_width = width - 2 - left - right

        lines: list[str] = []
        s = self.border

        # Top border
        lines.append(
            self.border_style.apply(
                s.top_left + s.top * (width - 2) + s.top_right,
                enabled=self.theme.enabled,
            )
        )

        # Top padding
        for _ in range(top):
            lines.append(
                s.left + " " * (width - 2) + s.right
            )

        # Title (if any)
        if self.title:
            lines.append(self._title_line(width))
            for _ in range(max(0, top - 1)):
                lines.append(
                    s.left + " " * (width - 2) + s.right
                )
        else:
            for _ in range(top):
                lines.append(
                    s.left + " " * (width - 2) + s.right
                )

        # Content
        for value in content:
            if not isinstance(value, str):
                value = str(value)
            value = self.text.pad(value, inner_width)
            visible = self.text.width(value)
            pad_right = max(0, inner_width - visible - left)
            lines.append(
                s.left
                + " " * left
                + value
                + " " * pad_right
                + " " * right
                + s.right
            )

        # Bottom padding
        for _ in range(bottom):
            lines.append(
                s.left + " " * (width - 2) + s.right
            )

        # Bottom border
        lines.append(
            self.border_style.apply(
                s.bottom_left + s.bottom * (width - 2) + s.bottom_right,
                enabled=self.theme.enabled,
            )
        )

        return "\n".join(lines)

    def _title_line(self, width: int) -> str:
        s = self.border
        label = f" {self.title} "
        available = width - 4

        truncated = self.text.truncate(label, available)
        remaining = max(0, available - (self.text.width(truncated) - 1))

        title_left = s.title_left or s.top
        title_right = s.title_right or s.top

        return (
            s.top_left
            + title_left
            + truncated
            + title_right * remaining
            + s.top_right
        )


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------


@dataclass
class Column:
    """A table column definition."""

    header: str
    width: int | None = None  # None = auto-size to content
    align: Align = "left"
    style: Style | None = None


class Table:
    """A bordered, multi-column table with headers and optional
    row striping.

    Columns can have explicit widths or auto-size.  Cells are
    truncated to fit their column width.
    """

    def __init__(
        self,
        columns: Sequence[Column],
        *,
        text: TerminalText,
        theme: ColorTheme | None = None,
        style: BorderStyle = ROUNDED,
        header_style: Style | None = None,
        row_striping: bool = False,
        border_style: Style | None = None,
    ) -> None:
        self.columns = list(columns)
        self.text = text
        self.theme = theme or DEFAULT_THEME
        self.border = style
        self.header_style = header_style or Style(fg=BRIGHT_WHITE, bold=True)
        self.row_striping = row_striping
        self.border_style = border_style

    def render(
        self,
        rows: Sequence[Sequence[str]],
        *,
        width: int | None = None,
    ) -> str:
        if not self.columns:
            return ""

        col_widths = self._compute_widths(rows, width)
        n = len(col_widths)
        top_parts = [self.border.top_left]
        for i, w in enumerate(col_widths):
            top_parts.append(self.border.top * w)
            if i < n - 1:
                top_parts.append("┬")
            else:
                top_parts.append(self.border.top_right)
        top_line = "".join(top_parts)

        mid_parts = [self.border.left]
        for i, w in enumerate(col_widths):
            mid_parts.append(self.border.top * w)
            if i < n - 1:
                mid_parts.append("┼")
            else:
                mid_parts.append(self.border.right)
        mid_line = "".join(mid_parts)

        bottom_parts = [self.border.bottom_left]
        for i, w in enumerate(col_widths):
            bottom_parts.append(self.border.bottom * w)
            if i < n - 1:
                bottom_parts.append("┴")
            else:
                bottom_parts.append(self.border.bottom_right)
        bottom_line = "".join(bottom_parts)

        lines: list[str] = [top_line]

        # Header
        header_cells = []
        for i, col in enumerate(self.columns):
            header = self.text.truncate(col.header, col_widths[i])
            header = self._align_text(header, col_widths[i], col.align)
            header_cells.append(self.header_style.apply(header, enabled=self.theme.enabled))
        lines.append(self._row_line(header_cells, col_widths))

        # Separator under header
        lines.append(mid_line)

        # Rows
        for row_index, row in enumerate(rows):
            cells = []
            for i, cell in enumerate(row):
                if i >= len(col_widths):
                    break
                if not isinstance(cell, str):
                    cell = str(cell)
                cell = self.text.truncate(cell, col_widths[i])
                cell = self._align_text(cell, col_widths[i], self.columns[i].align)
                cells.append(cell)
            line = self._row_line(cells, col_widths)
            if self.row_striping and row_index % 2 == 1:
                line = self.theme.muted.apply(line, enabled=self.theme.enabled)
            lines.append(line)

        lines.append(bottom_line)

        # Apply border styling to border lines
        styled = []
        for line in lines:
            if self.border_style and (
                line.startswith(self.border.top_left)
                or line.startswith(self.border.bottom_left)
                or line.startswith(self.border.left)
            ):
                styled.append(
                    self.border_style.apply(line, enabled=self.theme.enabled)
                )
            else:
                styled.append(line)

        return "\n".join(styled)

    def _align_text(
        self,
        text: str,
        width: int,
        align: Align,
    ) -> str:
        if align == "center":
            return self.text.center(text, width)
        if align == "right":
            return self.text.right(text, width)
        return self.text.pad(text, width)

    def _compute_widths(
        self,
        rows: Sequence[Sequence[str]],
        total_width: int | None,
    ) -> list[int]:
        widths = [self.text.width(col.header) for col in self.columns]

        for row in rows:
            for i, cell in enumerate(row):
                if i >= len(widths):
                    break
                if not isinstance(cell, str):
                    cell = str(cell)
                widths[i] = max(widths[i], self.text.width(cell))

        widths = [w + 2 for w in widths]  # padding

        if total_width is not None:
            total_needed = sum(widths) + len(widths) + 1
            if total_needed > total_width:
                scale = (total_width - len(widths) - 1) / sum(widths)
                widths = [max(4, int(w * scale)) for w in widths]

        return widths

    def _row_line(
        self,
        cells: Sequence[str],
        widths: Sequence[int],
    ) -> str:
        parts = [self.border.left]
        for i, cell in enumerate(cells):
            parts.append(cell)
            visible = self.text.width(cell)
            pad = max(0, widths[i] - visible - 1)
            parts.append(" " * pad)
            if i < len(cells) - 1:
                parts.append(self.border.right)
            else:
                parts.append(self.border.right)
        return "".join(parts)


# ---------------------------------------------------------------------------
# Rule
# ---------------------------------------------------------------------------


class Rule:
    """A horizontal rule / divider line with optional centered
    text.
    """

    def __init__(
        self,
        *,
        text: TerminalText,
        theme: ColorTheme | None = None,
        char: str = "─",
        style_obj: Style | None = None,
    ) -> None:
        self.text = text
        self.theme = theme or DEFAULT_THEME
        self.char = char
        self.style_obj = style_obj or Style(fg=BRIGHT_BLACK)

    def render(
        self,
        *,
        width: int,
        title: str | None = None,
    ) -> str:
        if title:
            label = f" {title} "
            truncated = self.text.truncate(label, width - 4)
            visible_w = self.text.width(truncated)
            remaining = max(0, width - visible_w - 2)
            left = remaining // 2
            right = remaining - left
            line = (
                self.char * left
                + truncated
                + self.char * right
            )
        else:
            line = self.char * width

        return self.style_obj.apply(line, enabled=self.theme.enabled)


# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------


class Columns:
    """Lay out multiple content blocks side by side.

    Each block is a list of strings; blocks are rendered row by
    row, with missing rows treated as empty.
    """

    def __init__(
        self,
        *blocks: Sequence[str],
        text: TerminalText,
        theme: ColorTheme | None = None,
        gutter: int = 2,
        align: Align = "left",
    ) -> None:
        self.blocks = [list(b) for b in blocks]
        self.text = text
        self.theme = theme or DEFAULT_THEME
        self.gutter = gutter
        self.align = align

    def render(self, *, width: int) -> str:
        if not self.blocks:
            return ""

        n = len(self.blocks)
        gutter_total = self.gutter * (n - 1)
        col_width = max(1, (width - gutter_total) // n)

        lines: list[str] = []
        max_rows = max(len(b) for b in self.blocks)

        for row in range(max_rows):
            parts: list[str] = []
            for i, block in enumerate(self.blocks):
                cell = block[row] if row < len(block) else ""
                cell = self.text._align(cell, col_width, self.align)
                parts.append(cell)
                if i < n - 1:
                    parts.append(" " * self.gutter)
            lines.append("".join(parts).rstrip())

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# ProgressBar
# ---------------------------------------------------------------------------


class ProgressBar:
    """A horizontal progress bar with optional percentage and
    label.

    Designed for live redraw: call `render` repeatedly with
    updated `completed` values.
    """

    def __init__(
        self,
        *,
        total: int = 100,
        width: int = 30,
        completed: int = 0,
        theme: ColorTheme | None = None,
        char: str = "█",
        track: str = "░",
        label: str | None = None,
        show_percent: bool = True,
    ) -> None:
        self.total = max(1, total)
        self.width = max(1, width)
        self.completed = min(max(0, completed), self.total)
        self.theme = theme or DEFAULT_THEME
        self.char = char
        self.track = track
        self.label = label
        self.show_percent = show_percent

    def update(self, completed: int) -> None:
        self.completed = min(max(0, completed), self.total)

    def render(self) -> str:
        filled = int(self.width * self.completed / self.total)
        bar = self.char * filled + self.track * (self.width - filled)

        parts: list[str] = []
        if self.label:
            parts.append(self.label)
        parts.append(bar)
        if self.show_percent:
            pct = int(100 * self.completed / self.total)
            parts.append(f"{pct:3d}%")

        line = " ".join(parts)
        return self.theme.primary.apply(line, enabled=self.theme.enabled)


# ---------------------------------------------------------------------------
# CodeBlock
# ---------------------------------------------------------------------------


class CodeBlock:
    """A syntax-highlighted code block rendered for terminal display.

    Uses Pygments if available for syntax highlighting; otherwise
    falls back to plain text with a border.  The language hint is
    used to select the Pygments lexer.
    """

    def __init__(
        self,
        code: str,
        *,
        text: TerminalText,
        language: str | None = None,
        theme: ColorTheme | None = None,
        title: str | None = None,
        line_numbers: bool = False,
        style: BorderStyle = ROUNDED,
    ) -> None:
        self.code = code
        self.text = text
        self.language = language
        self.theme = theme or DEFAULT_THEME
        self.title = title
        self.line_numbers = line_numbers
        self.border = style

        # Try Pygments for syntax highlighting; fall back gracefully.
        self._lexer = self._load_lexer(language)

    @staticmethod
    def _load_lexer(language: str | None):
        if not language:
            return None
        try:
            from pygments.lexers import get_lexer_by_name

            return get_lexer_by_name(language)
        except Exception:
            return None

    def render(self, *, width: int) -> str:
        inner_width = width - 4

        # Highlight with Pygments if available.
        if self._lexer is not None:
            try:
                from pygments import highlight
                from pygments.formatters import Terminal256Formatter

                highlighted = highlight(
                    self.code,
                    self._lexer,
                    Terminal256Formatter(style="monokai"),
                )
            except Exception:
                highlighted = self.code
        else:
            highlighted = self.code

        lines = highlighted.splitlines()

        # Add line numbers if requested.
        if self.line_numbers:
            max_digits = len(str(len(lines)))
            lines = [
                f"{i+1:>{max_digits}}  {line}"
                for i, line in enumerate(lines)
            ]
            inner_width -= max_digits + 2

        # Truncate each line to fit.
        truncated = [self.text.truncate(line, inner_width) for line in lines]

        # Build panel content.
        panel = Panel(
            self.text,
            theme=self.theme,
            style=self.border,
            title=self.title,
        )
        return panel.render(truncated, width=width)

