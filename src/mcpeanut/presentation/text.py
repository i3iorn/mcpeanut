from __future__ import annotations

import re
import textwrap
from collections.abc import Iterator

from wcwidth import wcwidth, wcswidth


_CSI = r"\x1b\[[0-?]*[ -/]*[@-~]"
_OSC = r"\x1b\][^\x07]*(?:\x07|\x1b\\)"
_ESC = r"\x1b[@-_]"

_ANSI_RE = re.compile(
    rf"(?:{_CSI})|(?:{_OSC})|(?:{_ESC})"
)


class TerminalText:
    """ANSI-aware terminal text operations."""

    def strip_ansi(self, text: str) -> str:
        return _ANSI_RE.sub("", text)

    def width(self, text: str) -> int:
        visible = self.strip_ansi(text)
        measured = wcswidth(visible)

        if measured >= 0:
            return measured

        return sum(
            max(0, wcwidth(char))
            for char in visible
        )

    def tokens(self, text: str) -> Iterator[tuple[str, bool]]:
        position = 0

        for match in _ANSI_RE.finditer(text):
            if match.start() > position:
                yield text[position:match.start()], False

            yield match.group(), True
            position = match.end()

        if position < len(text):
            yield text[position:], False

    def truncate(self, text: str, width: int) -> str:
        if width <= 0:
            return ""

        result: list[str] = []
        used = 0

        for token, ansi in self.tokens(text):
            if ansi:
                result.append(token)
                continue

            for char in token:
                char_width = max(0, wcwidth(char))

                if used + char_width > width:
                    return "".join(result)

                result.append(char)
                used += char_width

        return "".join(result)

    def pad(self, text: str, width: int) -> str:
        text = self.truncate(text, width)
        return text + " " * max(0, width - self.width(text))

    def center(self, text: str, width: int) -> str:
        text = self.truncate(text, width)

        padding = max(0, width - self.width(text))
        left = padding // 2

        return (
            " " * left
            + text
            + " " * (padding - left)
        )

    def right(self, text: str, width: int) -> str:
        text = self.truncate(text, width)

        return (
            " " * max(0, width - self.width(text))
            + text
        )

    def wrap(
        self,
        text: str,
        width: int,
        *,
        indent: str = "",
        subsequent_indent: str | None = None,
    ) -> list[str]:
        width = max(1, width)

        if subsequent_indent is None:
            subsequent_indent = indent

        # Keep the common case simple, but preserve line breaks.
        if not _ANSI_RE.search(text):
            lines = text.splitlines(keepends=True)
            result: list[str] = []
            for raw_line in lines:
                # Remove any embedded newlines for wrapping, but keep paragraph structure.
                content = raw_line.rstrip("\n\r")
                wrapped = textwrap.wrap(
                    content,
                    width=width,
                    initial_indent=indent if result == [] else subsequent_indent,
                    subsequent_indent=subsequent_indent,
                    break_long_words=False,
                    break_on_hyphens=False,
                    replace_whitespace=False,
                ) or [""]
                result.extend(wrapped)
            if result == []:
                result = [""]
            return result

        # ANSI-aware fallback: split by visible lines, wrap each.
        visible = self.strip_ansi(text)
        raw_lines = text.splitlines(keepends=True)
        result: list[str] = []
        for raw_line in raw_lines:
            visible_line = self.strip_ansi(raw_line)
            plain_lines = textwrap.wrap(
                visible_line,
                width=max(1, width),
                break_long_words=False,
                break_on_hyphens=False,
                replace_whitespace=False,
            ) or [""]
            result.extend(self._restore_ansi(raw_line, plain_lines))
        return result or [""]

    def _restore_ansi(
        self,
        original: str,
        lines: list[str],
    ) -> list[str]:
        """Restore ANSI tokens according to visible character offsets.

        This deliberately keeps the implementation conservative.
        ANSI state management can be expanded independently without
        changing the public text API.
        """
        boundaries: list[int] = []
        offset = 0

        for line in lines:
            offset += self.width(line)
            boundaries.append(offset)

        result: list[str] = []
        current: list[str] = []

        visible_offset = 0
        boundary_index = 0

        for token, ansi in self.tokens(original):
            if ansi:
                current.append(token)
                continue

            for char in token:
                if boundary_index >= len(boundaries):
                    break

                current.append(char)
                visible_offset += max(0, wcwidth(char))

                if visible_offset >= boundaries[boundary_index]:
                    result.append("".join(current))
                    current = []
                    boundary_index += 1

        if current:
            result.append("".join(current))

        while len(result) < len(lines):
            result.append("")

        return result

    def clean(self, text: object) -> str:
        raw = str(text)
        # Preserve line breaks and list formatting; clean whitespace per line.
        lines = raw.splitlines()
        cleaned_lines = []
        for line in lines:
            stripped = line.strip()
            # Keep empty lines as paragraph breaks; collapse multiple spaces.
            cleaned_line = " ".join(stripped.split()) if stripped else ""
            cleaned_lines.append(cleaned_line)
        # Filter out excessive consecutive empty lines but keep single breaks.
        result: list[str] = []
        prev_empty = False
        for line in cleaned_lines:
            is_empty = line == ""
            if is_empty and prev_empty:
                continue
            result.append(line)
            prev_empty = is_empty
        # Trim leading/trailing blank lines.
        while result and result[0] == "":
            result.pop(0)
        while result and result[-1] == "":
            result.pop()
        return "\n".join(result)
