from __future__ import annotations

import pytest

from mcpeanut.presentation import output


def test_verbosity_rejects_a_level_above_the_maximum():
    """Regression lock: `if 0 > lvl > 3` is a chained comparison
    requiring lvl < 0 AND lvl > 3 simultaneously, which is
    impossible — the intended bounds check never fired for any
    input, so an out-of-range level silently passed through."""

    with pytest.raises(ValueError, match="0-3"):
        output.verbosity(4, "message")


def test_verbosity_rejects_a_negative_level():

    with pytest.raises(ValueError, match="0-3"):
        output.verbosity(-1, "message")


def test_verbosity_accepts_every_level_in_range(capsys):

    for lvl in (0, 1, 2, 3):
        output.verbosity(lvl, "message")
