from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator, Sequence
from warnings import warn

from mcpeanut.config import SHOW_SPINNER, VERBOSITY
from mcpeanut.presentation.layout import Box
from mcpeanut.presentation.style import ROUNDED
from mcpeanut.presentation.terminal import Terminal
from mcpeanut.presentation.text import TerminalText
from mcpeanut.presentation.types import Command, Tool
from mcpeanut.presentation.widgets import PeanutWidgets
from mcpeanut.spinner import Spinner


MIN_VERBOSITY = 0
MAX_VERBOSITY = 3


class Output:
    """Application-facing terminal output."""
    PROMPT = "🥜 mcp> "

    def __init__(
        self,
        terminal: Terminal,
        widgets: PeanutWidgets,
        verbosity: int | None = None,
        show_spinner: bool | None = None,
    ):
        self.terminal = terminal
        self.widgets = widgets

        # Runtime state, not frozen module constants: the config
        # file supplies the default, and the CLI overrides it once
        # arguments are parsed (see cli.main). Reading the config
        # constant directly at each call site — which is what this
        # used to do — made -v/-vv/-vvv and --silent inert, since
        # nothing could change the value after import.
        self._verbosity = (
            VERBOSITY if verbosity is None else verbosity
        )
        self.show_spinner = (
            bool(SHOW_SPINNER) if show_spinner is None else show_spinner
        )

    @property
    def verbosity_level(self) -> int:
        """The threshold messages are currently gated against."""

        return self._verbosity

    def set_verbosity(self, level: int) -> None:
        """Set the threshold `verbosity()` messages are gated against.

        An out-of-range level warns once and is clamped rather than
        raising: this value can come from a hand-edited
        mcpeanut.yaml, and a typo there should not take down the
        whole CLI.
        """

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

    def status(self, message: str) -> None:
        print(f"• {message}", file=sys.stderr)

    def success(self, message: str) -> None:
        print(f"✓ {message}", file=sys.stderr)

    def error(self, message: str) -> None:
        print(f"✗ {message}", file=sys.stderr)

    def verbosity(self, lvl: int, msg: str) -> None:
        if lvl < MIN_VERBOSITY or lvl > MAX_VERBOSITY:
            raise ValueError(f"Verbosity levels available is 0-3. Attempted to use {lvl}.")

        if not isinstance(msg, str):
            raise TypeError(f"Message must be of type str, not {type(msg)}.")

        if lvl <= self._verbosity:
            print(str("v"*lvl).rjust(6) + " " + msg)

    @contextlib.contextmanager
    def spinner(
        self,
        message: str,
    ) -> Iterator[Spinner | None]:
        """Run with a progress spinner, if one is enabled.

        The one place the "start a spinner iff allowed, always
        stop it" pattern lives. Both model loops — the plain
        runner and the orchestration pipeline — run underneath
        this, so the two execution paths present the same
        progress affordance instead of one spinning and the
        other sitting quietly.

        Reads `self.show_spinner` at entry (the CLI's --silent
        turns it off), never the frozen config constant.

        Yields the active Spinner (or None when disabled) so the
        calling workflow can update its message — e.g. flip to
        "Stopping current request" when a stop is requested.
        """

        spinner = Spinner(message) if self.show_spinner else None

        if spinner is not None:
            spinner.start()

        try:
            yield spinner
        finally:
            if spinner is not None:
                spinner.stop()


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