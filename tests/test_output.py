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


def test_terminal_follows_reassigned_streams(capsys):
    """Regression lock (#17): Terminal's stream fields defaulted to
    the sys.stdout/sys.stderr *objects*, evaluated once when the
    dataclass was created. That bound every Terminal — including
    the module-level singleton — to the streams present at import,
    so redirect_stdout/capsys/an embedding process were ignored."""

    import io
    from contextlib import redirect_stdout, redirect_stderr

    from mcpeanut.presentation.terminal import Terminal

    terminal = Terminal()

    out = io.StringIO()
    with redirect_stdout(out):
        terminal.write("captured stdout")

    err = io.StringIO()
    with redirect_stderr(err):
        terminal.error("captured stderr")

    assert "captured stdout" in out.getvalue()
    assert "captured stderr" in err.getvalue()


def test_terminal_still_honours_explicitly_passed_streams():
    """Passing a stream in must keep overriding the process
    streams — that's how a caller redirects output deliberately."""

    import io

    from mcpeanut.presentation.terminal import Terminal

    target = io.StringIO()

    Terminal(stdout=target).write("explicit")

    assert "explicit" in target.getvalue()
