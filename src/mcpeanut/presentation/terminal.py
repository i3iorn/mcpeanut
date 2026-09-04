from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from typing import TextIO

from .types import TerminalSize


@dataclass
class Terminal:
    """Access to terminal dimensions and output streams."""

    stdout: TextIO = sys.stdout
    stderr: TextIO = sys.stderr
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
        print(text, file=self.stdout)

    def error(self, text: str = "") -> None:
        print(text, file=self.stderr)
