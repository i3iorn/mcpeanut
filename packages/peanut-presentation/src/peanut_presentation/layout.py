from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .style import BorderStyle, ROUNDED
from .text import TerminalText


Align = Literal["left", "center", "right"]


@dataclass
class Box:
    """A terminal box layout."""

    text: TerminalText
    style: BorderStyle = ROUNDED

    def render(
        self,
        content: Sequence[str],
        *,
        width: int,
        title: str | None = None,
        align: Align = "left",
    ) -> list[str]:
        if width < 4:
            raise ValueError("Box width must be at least 4")

        inner_width = width - 4

        lines = [
            self._top(width, title),
        ]

        for value in content:
            if not isinstance(value, str):
                value = str(value)
            value = self._align(value, inner_width, align)

            lines.append(
                f"{self.style.left} "
                f"{value}"
                f" {self.style.right}"
            )

        lines.append(self._bottom(width))

        return lines

    def _top(
        self,
        width: int,
        title: str | None,
    ) -> str:
        style = self.style

        if not title:
            return (
                style.top_left
                + style.top * (width - 2)
                + style.top_right
            )

        title_left = style.title_left or style.top
        title_right = style.title_right or style.top

        available = width - 4
        label = self.text.truncate(
            f" {title} ",
            available,
        )

        remaining = max(
            0,
            available - (self.text.width(label) - 1),
        )

        return (
            style.top_left
            + title_left
            + label
            + title_right * remaining
            + style.top_right
        )

    def _bottom(self, width: int) -> str:
        style = self.style

        return (
            style.bottom_left
            + style.bottom * (width - 2)
            + style.bottom_right
        )

    def _align(
        self,
        value: str,
        width: int,
        align: Align,
    ) -> str:
        """Align text within a box.

        Args:
            value: The text to align.
            width: The width of the content area (excluding padding).
            align: Text alignment.

        Returns:
            The aligned text.

        Raises:
            ValueError: If an unsupported alignment is provided.
        """
        match align:
            case "left":
                return self.text.pad(value, width)
            case "center":
                return self.text.center(value, width)
            case "right":
                return self.text.right(value, width)
            case _:
                raise ValueError(
                    f"Unsupported alignment '{align}'. "
                    f"Supported alignments are: 'left', 'center', 'right'."
                )
