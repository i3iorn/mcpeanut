from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from typing import TextIO

from .types import TerminalSize


@dataclass
class Terminal:
    """Access to terminal dimensions and output streams.

    The streams default to None rather than to `sys.stdout` /
    `sys.stderr` directly: a dataclass field default is evaluated
    once, when the class is created, so capturing the stream
    objects here would permanently bind every Terminal (including
    the module-level singleton in `presentation/__init__.py`) to
    whichever streams existed at import time. Anything that
    replaces them afterwards — contextlib.redirect_stdout, pytest's
    capsys, an embedding process — would then be ignored.

    Passing a stream explicitly still works, and is how a caller
    hands this object somewhere other than the current process
    streams.
    """

    stdout: TextIO | None = None
    stderr: TextIO | None = None
    default_columns: int = 80
    default_rows: int = 24

    def size(self) -> TerminalSize:
        size = shutil.get_terminal_size(
            fallback=(self.default_columns, self.default_rows),
        )

        return TerminalSize(
            columns=size.columns,
            rows=size.lines,
        )

    def width(self, minimum: int = 1) -> int:
        return max(minimum, self.size().columns)

    def write(self, text: str = "") -> None:
        print(text, file=self.stdout if self.stdout is not None else sys.stdout)

    def error(self, text: str = "") -> None:
        print(text, file=self.stderr if self.stderr is not None else sys.stderr)
