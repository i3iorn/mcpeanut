from __future__ import annotations

import sys
from collections.abc import Sequence
from warnings import warn

from .terminal import Terminal
from .types import Command, Tool
from .widgets import PeanutWidgets
from ..config import VERBOSITY


class Output:
    """Application-facing terminal output."""
    PROMPT = "🥜 mcp> "

    def __init__(
        self,
        terminal: Terminal,
        widgets: PeanutWidgets,
    ):
        self.terminal = terminal
        self.widgets = widgets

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
    ) -> str:
        width = width or self.terminal.width()

        return self.widgets.feedback_prompt(
            width=width,
        )

    def status(self, message: str) -> None:
        print(f"• {message}", file=sys.stderr)

    def success(self, message: str) -> None:
        print(f"✓ {message}", file=sys.stderr)

    def error(self, message: str) -> None:
        print(f"✗ {message}", file=sys.stderr)

    def verbosity(self, lvl: int, msg: str) -> None:
        if lvl < 0 or lvl > 3:
            raise ValueError(f"Verbosity levels available is 0-3. Attempted to use {lvl}.")

        if not isinstance(msg, str):
            raise TypeError(f"Message must be of type str, not {type(msg)}.")

        if lvl <= VERBOSITY:
            print(str("v"*lvl).rjust(4) + " " + msg)
