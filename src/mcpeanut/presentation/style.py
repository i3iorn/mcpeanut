from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BorderStyle:
    top_left: str
    top: str
    top_right: str

    left: str
    right: str

    bottom_left: str
    bottom: str
    bottom_right: str

    title_left: str | None = None
    title_right: str | None = None


ROUNDED = BorderStyle(
    top_left="╭",
    top="─",
    top_right="╮",
    left="│",
    right="│",
    bottom_left="╰",
    bottom="─",
    bottom_right="╯",
    title_left="─",
    title_right="─",
)

SQUARE = BorderStyle(
    top_left="┌",
    top="─",
    top_right="┐",
    left="│",
    right="│",
    bottom_left="└",
    bottom="─",
    bottom_right="┘",
    title_left="─",
    title_right="─",
)

DOUBLE = BorderStyle(
    top_left="╔",
    top="═",
    top_right="╗",
    left="║",
    right="║",
    bottom_left="╚",
    bottom="═",
    bottom_right="╝",
    title_left="═",
    title_right="═",
)

ASCII = BorderStyle(
    top_left="+",
    top="-",
    top_right="+",
    left="|",
    right="|",
    bottom_left="+",
    bottom="+",
    bottom_right="+",
    title_left="-",
    title_right="-",
)
