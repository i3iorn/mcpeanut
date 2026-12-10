from __future__ import annotations

import contextlib
import sys
import threading
from collections.abc import Iterator, Sequence
from typing import Any
from warnings import warn

from mcpeanut.config import SHOW_SPINNER, VERBOSITY
from peanut_presentation.colors import (
    BRIGHT_CYAN,
    BRIGHT_GREEN,
    BRIGHT_RED,
    BRIGHT_YELLOW,
    CYAN,
    ColorTheme,
    DEFAULT_THEME,
    Style,
    styled,
)
from peanut_presentation.components import (
    Panel,
    Table,
    Column,
    Rule,
    ProgressBar,
    CodeBlock,
)
from peanut_presentation.formatters import ResultFormatter
from peanut_presentation.layout import Box
from peanut_presentation.spinner import Spinner as PresentationSpinner
from peanut_presentation.style import ROUNDED
from peanut_presentation.terminal import Terminal
from peanut_presentation.text import TerminalText
from peanut_presentation.types import Command, Tool
from peanut_presentation.widgets import PeanutWidgets


MIN_VERBOSITY = 0
MAX_VERBOSITY = 3


class Output:
    """Application-facing terminal output.

    Built on top of peanut_presentation components.  Provides
    the same methods as before plus new structured-output methods
    (panels, tables, rules, progress bars, formatted tool results,
    JSON, etc.).
    """

    PROMPT = "🥜 mcp> "

    def __init__(
        self,
        terminal: Terminal,
        widgets: PeanutWidgets,
        verbosity: int | None = None,
        show_spinner: bool | None = None,
        theme: ColorTheme | None = None,
    ):
        self.terminal = terminal
        self.widgets = widgets
        self.theme = theme or DEFAULT_THEME

        self._formatter = ResultFormatter(
            text=TerminalText(),
            theme=self.theme,
        )

        self._verbosity = (
            VERBOSITY if verbosity is None else verbosity
        )
        self.show_spinner = (
            bool(SHOW_SPINNER) if show_spinner is None else show_spinner
        )
        # Serializes whole output blocks: verbose/status lines can
        # be emitted from worker threads (parallel orchestrator
        # steps), and a multi-line block must not interleave with
        # another thread's halfway through.
        self._write_lock = threading.RLock()
        # The spinner currently animating, if any (set by the
        # spinner() context manager). Writes pause it so their
        # lines are not glued onto its carriage-return redraws.
        self._active_spinner: PresentationSpinner | None = None

    @property
    def is_tty(self) -> bool:
        """True when both stdout and stderr are attached to a TTY.

        Background-daemon mode typically has no TTY; this gate lets
        output degrade gracefully (no spinners, no escape codes,
        plain text to the log) instead of crashing or emitting
        control characters into a pipe.
        """

        out = getattr(sys.stdout, "isatty", lambda: False)()
        err = getattr(sys.stderr, "isatty", lambda: False)()
        return bool(out and err)

    @property
    def verbosity_level(self) -> int:
        return self._verbosity

    def set_verbosity(self, level: int) -> None:
        if not isinstance(level, int) or isinstance(level, bool):
            raise TypeError(
                f"Verbosity level must be an int, not {type(level).__name__}."
            )

        if level < MIN_VERBOSITY or level > MAX_VERBOSITY:
            warn(
                f"Verbosity levels available are "
                f"{MIN_VERBOSITY}-{MAX_VERBOSITY}; clamping {level}.",
                stacklevel=2,
            )
            level = max(MIN_VERBOSITY, min(MAX_VERBOSITY, level))

        self._verbosity = level

    # ---------------------------------------------------------------
    # Colored status messages
    # ---------------------------------------------------------------

    def status(self, message: str) -> None:
        self._write_stderr(styled("• ", fg=BRIGHT_CYAN, bold=True) + message)

    def success(self, message: str) -> None:
        self._write_stderr(styled("✓ ", fg=BRIGHT_GREEN, bold=True) + message)

    def error(self, message: str) -> None:
        self._write_stderr(styled("✗ ", fg=BRIGHT_RED, bold=True) + message)

    def warning(self, message: str) -> None:
        self._write_stderr(styled("⚠ ", fg=BRIGHT_YELLOW, bold=True) + message)

    def info(self, message: str) -> None:
        self._write_stderr(styled("ℹ ", fg=CYAN) + message)

    def status_bar(self, line: str) -> None:
        """One dim line above the prompt; styling applied to the
        whole pre-truncated plain line so width stays exact."""
        self._write_stderr(styled(line, dim=True, theme=self.theme))

    @contextlib.contextmanager
    def _spinner_paused(self) -> Iterator[None]:
        spinner = self._active_spinner
        if spinner is None:
            yield
            return

        spinner.suspend()
        try:
            yield
        finally:
            spinner.resume()

    def _write_stderr(self, text: str) -> None:
        stream = self.terminal.stderr if self.terminal.stderr is not None else sys.stderr
        with self._write_lock, self._spinner_paused():
            try:
                print(text, file=stream)
            except UnicodeEncodeError:
                # Console code page (e.g. Windows cp1252) can't encode
                # every glyph in tool-sourced text: replace, don't crash.
                try:
                    encoding = getattr(stream, "encoding", None) or "utf-8"
                    safe_text = text.encode(encoding, errors="replace").decode(encoding)
                    print(safe_text, file=stream)
                except (OSError, BrokenPipeError):
                    pass
            except (OSError, BrokenPipeError):
                # No usable stderr (background daemon, closed stream):
                # best-effort only, never crash the daemon over output.
                pass

    def _safe_write(self, text: str) -> None:
        """Write to stdout, degrading silently when no stream exists."""

        with self._write_lock, self._spinner_paused():
            try:
                self.terminal.write(text)
            except (OSError, BrokenPipeError):
                pass

    # ---------------------------------------------------------------
    # Structured output (new)
    # ---------------------------------------------------------------

    def panel(
        self,
        content: Sequence[str],
        *,
        width: int | None = None,
        title: str | None = None,
        border_color: str | None = None,
    ) -> None:
        width = width or self.terminal.width()
        style = None
        if border_color:
            style = Style(fg=border_color)
        panel = Panel(
            TerminalText(),
            theme=self.theme,
            style=ROUNDED,
            title=title,
            border_style=style,
        )
        self.terminal.write()
        self.terminal.write(panel.render(content, width=width))
        self.terminal.write()

    def rule(
        self,
        *,
        width: int | None = None,
        title: str | None = None,
    ) -> None:
        width = width or self.terminal.width()
        rule = Rule(
            text=TerminalText(),
            theme=self.theme,
        )
        self.terminal.write()
        self.terminal.write(rule.render(width=width, title=title))
        self.terminal.write()

    def table(
        self,
        columns: Sequence[Column],
        rows: Sequence[Sequence[str]],
        *,
        width: int | None = None,
    ) -> None:
        width = width or self.terminal.width()
        table = Table(
            columns=list(columns),
            text=TerminalText(),
            theme=self.theme,
            style=ROUNDED,
        )
        self.terminal.write()
        self.terminal.write(table.render(rows, width=width))
        self.terminal.write()

    def progress(
        self,
        *,
        total: int,
        completed: int,
        label: str | None = None,
        width: int | None = None,
    ) -> None:
        width = width or self.terminal.width()
        bar = ProgressBar(
            total=total,
            width=min(width - 10, 40),
            completed=completed,
            theme=self.theme,
            label=label,
        )
        self.terminal.write(bar.render())

    def json(
        self,
        data: Any,
        *,
        width: int | None = None,
        title: str | None = None,
    ) -> None:
        width = width or self.terminal.width()
        self.terminal.write()
        self.terminal.write(
            self._formatter.json(data, width=width, title=title)
        )
        self.terminal.write()

    def code(
        self,
        code: str,
        *,
        width: int | None = None,
        language: str | None = None,
        title: str | None = None,
        line_numbers: bool = False,
    ) -> None:
        width = width or self.terminal.width()
        self.terminal.write()
        block = CodeBlock(
            code,
            text=TerminalText(),
            language=language,
            theme=self.theme,
            title=title,
            line_numbers=line_numbers,
        )
        self.terminal.write(block.render(width=width))
        self.terminal.write()

    def tool_result(
        self,
        result: Any,
        *,
        width: int | None = None,
        tool_name: str | None = None,
    ) -> None:
        width = width or self.terminal.width()
        self.terminal.write()
        self.terminal.write(
            self._formatter.tool_result(
                result,
                width=width,
                tool_name=tool_name,
            )
        )
        self.terminal.write()

    def tool_results(
        self,
        results: list[tuple[str, Any]],
        *,
        width: int | None = None,
    ) -> None:
        width = width or self.terminal.width()
        self.terminal.write()
        self.terminal.write(
            self._formatter.tool_results(results, width=width)
        )
        self.terminal.write()

    # ---------------------------------------------------------------
    # Existing methods (unchanged behavior)
    # ---------------------------------------------------------------

    def response(
        self,
        response: str,
        *,
        width: int | None = None,
    ) -> None:
        width = width or self.terminal.width()

        self.terminal.write()
        self.terminal.write(
            self.widgets.response(
                response,
                width=width,
            )
        )
        self.terminal.write()

    def banner(
        self,
        *,
        model: str,
        tools: Sequence[Tool],
        width: int | None = None,
        provider: str | None = None,
        context_length: int | None = None,
        max_output_tokens: int | None = None,
        commands: Sequence[str] = (),
    ) -> None:
        width = width or self.terminal.width()

        self.terminal.write()
        self.terminal.write(
            self.widgets.banner(
                model=model,
                tools=tools,
                width=width,
                provider=provider,
                context_length=context_length,
                max_output_tokens=max_output_tokens,
                commands=commands,
            )
        )
        self.terminal.write()

    def tools(
        self,
        tools: Sequence[Tool],
        *,
        width: int | None = None,
    ) -> None:
        width = width or self.terminal.width()

        self.terminal.write()
        self.terminal.write(
            self.widgets.tools(
                tools,
                width=width,
            )
        )
        self.terminal.write()

    def help(
        self,
        commands: Sequence[Command],
        *,
        width: int | None = None,
    ) -> None:
        width = width or self.terminal.width()

        self.terminal.write()
        self.terminal.write(
            self.widgets.help(
                commands,
                width=width,
            )
        )
        self.terminal.write()

    def feedback_prompt(
        self,
        *,
        width: int | None = None,
        tags: Sequence[str] | None = None,
    ) -> str:
        width = width or self.terminal.width()

        return self.widgets.feedback_prompt(
            width=width,
            tags=tags,
        )

    def verbosity(self, lvl: int, msg: str) -> None:
        if lvl < MIN_VERBOSITY or lvl > MAX_VERBOSITY:
            raise ValueError(f"Verbosity levels available is 0-3. Attempted to use {lvl}.")

        if not isinstance(msg, str):
            raise TypeError(f"Message must be of type str, not {type(msg)}.")

        if lvl <= self._verbosity:
            rendered = self.widgets.verbose(
                msg,
                level=lvl,
                width=self.terminal.width(),
            )
            self._write_stderr(styled(rendered, dim=True, theme=self.theme))

    @contextlib.contextmanager
    def spinner(
        self,
        message: str,
    ) -> Iterator[PresentationSpinner | None]:
        """Run with a progress spinner, if one is enabled.

        Skips entirely when `show_spinner` is False (e.g. --silent or
        background daemon mode), yielding None so the caller can
        continue without a spinner.
        """

        if not self.show_spinner:
            yield None
            return

        spinner = PresentationSpinner(message)

        previous = self._active_spinner
        self._active_spinner = spinner
        spinner.start()

        try:
            yield spinner
        finally:
            spinner.stop()
            self._active_spinner = previous


# ============================================================
# The shared Output singleton
# ============================================================
#
# The one console facade every package prints through, assembled
# from presentation's building blocks. It lives here, next to the
# Output class, rather than inside `presentation`: presentation
# owns the stateless widgets, while this module owns the
# application-facing singleton that config can tune and that the
# whole codebase depends on.
#

text = TerminalText()

box = Box(
    text=text,
    style=ROUNDED,
)

widgets = PeanutWidgets(
    text=text,
    box=box,
)

terminal = Terminal()

output = Output(
    terminal=terminal,
    widgets=widgets,
)


__all__ = [
    "MIN_VERBOSITY",
    "MAX_VERBOSITY",
    "Output",
    "output",
]
