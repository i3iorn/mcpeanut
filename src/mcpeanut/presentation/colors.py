"""ANSI color and style support for terminal output.

Provides color constants, a `Style` dataclass for combining
foreground/background/attributes, and a `ColorTheme` for
configurable theming (default, high-contrast, no-color).

Colors are only emitted when the terminal supports them
(`ColorTheme.enabled`).  When disabled, all style methods return
the plain string unchanged — safe for pipes, logs, and
non-TTY output.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# ANSI escape sequences
# ---------------------------------------------------------------------------

_RESET = "\x1b[0m"
_BOLD = "\x1b[1m"
_DIM = "\x1b[2m"
_ITALIC = "\x1b[3m"
_UNDERLINE = "\x1b[4m"
_BLINK = "\x1b[5m"
_REVERSE = "\x1b[7m"
_STRIKETHROUGH = "\x1b[9m"

# 8 basic colors (foreground / background pairs)
_BLACK = (30, 40)
_RED = (31, 41)
_GREEN = (32, 42)
_YELLOW = (33, 43)
_BLUE = (34, 44)
_MAGENTA = (35, 45)
_CYAN = (36, 46)
_WHITE = (37, 47)

# Bright variants
_BRIGHT_BLACK = (90, 100)
_BRIGHT_RED = (91, 101)
_BRIGHT_GREEN = (92, 102)
_BRIGHT_YELLOW = (93, 103)
_BRIGHT_BLUE = (94, 104)
_BRIGHT_MAGENTA = (95, 105)
_BRIGHT_CYAN = (96, 106)
_BRIGHT_WHITE = (97, 107)


def _fg(code: int) -> str:
    return f"\x1b[{code}m"


def _bg(code: int) -> str:
    return f"\x1b[{code}m"


# ---------------------------------------------------------------------------
# Named color constants (foreground only, as raw escape strings)
# ---------------------------------------------------------------------------

BLACK = _fg(_BLACK[0])
RED = _fg(_RED[0])
GREEN = _fg(_GREEN[0])
YELLOW = _fg(_YELLOW[0])
BLUE = _fg(_BLUE[0])
MAGENTA = _fg(_MAGENTA[0])
CYAN = _fg(_CYAN[0])
WHITE = _fg(_WHITE[0])

BRIGHT_BLACK = _fg(_BRIGHT_BLACK[0])
BRIGHT_RED = _fg(_BRIGHT_RED[0])
BRIGHT_GREEN = _fg(_BRIGHT_GREEN[0])
BRIGHT_YELLOW = _fg(_BRIGHT_YELLOW[0])
BRIGHT_BLUE = _fg(_BRIGHT_BLUE[0])
BRIGHT_MAGENTA = _fg(_BRIGHT_MAGENTA[0])
BRIGHT_CYAN = _fg(_BRIGHT_CYAN[0])
BRIGHT_WHITE = _fg(_BRIGHT_WHITE[0])

RESET = _RESET
BOLD = _BOLD
DIM = _DIM
ITALIC = _ITALIC
UNDERLINE = _UNDERLINE


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Style:
    """A combination of foreground color, background color, and
    text attributes (bold, dim, etc.).

    Use ``Style.apply(text)`` to wrap text with ANSI escapes.
    When the owning theme has color disabled, `apply` returns the
    text unchanged.
    """

    fg: str | None = None
    bg: str | None = None
    bold: bool = False
    dim: bool = False
    italic: bool = False
    underline: bool = False

    def apply(self, text: str, *, enabled: bool = True) -> str:
        if not enabled or not text:
            return text

        parts: list[str] = []
        if self.fg:
            parts.append(self.fg)
        if self.bg:
            parts.append(self.bg)
        if self.bold:
            parts.append(_BOLD)
        if self.dim:
            parts.append(_DIM)
        if self.italic:
            parts.append(_ITALIC)
        if self.underline:
            parts.append(_UNDERLINE)

        if not parts:
            return text

        return "".join(parts) + text + _RESET


# ---------------------------------------------------------------------------
# Color theme
# ---------------------------------------------------------------------------


@dataclass
class ColorTheme:
    """Controls whether and how color is applied to output.

    `enabled` defaults to True when stdout is a TTY, False
    otherwise.  Set it explicitly to force color on/off.
    """

    enabled: bool
    primary: Style = field(default_factory=lambda: Style(fg=BLUE, bold=True))
    secondary: Style = field(default_factory=lambda: Style(fg=BRIGHT_BLACK))
    success: Style = field(default_factory=lambda: Style(fg=GREEN, bold=True))
    warning: Style = field(default_factory=lambda: Style(fg=YELLOW, bold=True))
    error: Style = field(default_factory=lambda: Style(fg=RED, bold=True))
    info: Style = field(default_factory=lambda: Style(fg=CYAN))
    muted: Style = field(default_factory=lambda: Style(fg=BRIGHT_BLACK))
    accent: Style = field(default_factory=lambda: Style(fg=MAGENTA, bold=True))

    @classmethod
    def auto(cls) -> "ColorTheme":
        """Create a theme with color enabled iff stdout is a TTY."""
        return cls(enabled=_is_tty())

    @classmethod
    def no_color(cls) -> "ColorTheme":
        """Create a theme with all styling disabled."""
        return cls(enabled=False)

    @classmethod
    def high_contrast(cls) -> "ColorTheme":
        """Create a high-contrast theme for accessibility."""
        return cls(
            enabled=True,
            primary=Style(fg=BRIGHT_WHITE, bg=_bg(_BLACK[1]), bold=True),
            secondary=Style(fg=WHITE),
            success=Style(fg=BRIGHT_GREEN, bg=_bg(_BLACK[1]), bold=True),
            warning=Style(fg=BRIGHT_YELLOW, bg=_bg(_BLACK[1]), bold=True),
            error=Style(fg=BRIGHT_RED, bg=_bg(_BLACK[1]), bold=True),
            info=Style(fg=BRIGHT_CYAN, bg=_bg(_BLACK[1])),
            muted=Style(fg=BRIGHT_BLACK, bg=_bg(_WHITE[1])),
            accent=Style(fg=BRIGHT_MAGENTA, bg=_bg(_BLACK[1]), bold=True),
        )


def _is_tty() -> bool:
    try:
        return os.isatty(1)
    except (AttributeError, OSError):
        return False


# Default theme: auto-detected at import time
DEFAULT_THEME = ColorTheme.auto()


def styled(
    text: str,
    *,
    fg: str | None = None,
    bg: str | None = None,
    bold: bool = False,
    dim: bool = False,
    italic: bool = False,
    underline: bool = False,
    theme: ColorTheme | None = None,
) -> str:
    """Apply ad-hoc styling to text using the given theme (or the
    default theme)."""
    style = Style(
        fg=fg,
        bg=bg,
        bold=bold,
        dim=dim,
        italic=italic,
        underline=underline,
    )
    return style.apply(text, enabled=(theme or DEFAULT_THEME).enabled)
