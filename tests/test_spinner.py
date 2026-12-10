"""Spinner suspend/resume: other output must not glue onto the
spinner's carriage-return line.

Regression context: with -vvv the transcript read
``⠋ MCPeanut is working...  v Planning...`` — the verbose line was
appended to the spinner's current frame, and the next animation
tick overwrote its start. ``suspend()``/``resume()`` (and the
context-manager / print() forms) exist so a write can clear the
line, emit cleanly, and redraw.
"""

from __future__ import annotations

import io
import time

from peanut_presentation.spinner import Spinner

from mcpeanut.console.output import output

CLEAR = "\r\033[2K"


def wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def test_suspend_stops_frames_and_resume_redraws_immediately():
    stream = io.StringIO()
    spinner = Spinner("Working", interval=0.01, stream=stream)
    spinner.start()
    try:
        assert wait_until(lambda: "Working" in stream.getvalue())

        spinner.suspend()
        after_suspend = stream.getvalue()
        assert CLEAR in after_suspend

        time.sleep(0.08)
        assert stream.getvalue() == after_suspend

        spinner.resume()
        # The outermost resume redraws synchronously — no tick wait.
        assert stream.getvalue() != after_suspend
        assert "Working" in stream.getvalue()[len(after_suspend):]
    finally:
        spinner.stop()


def test_nested_suspends_only_resume_at_the_outermost_level():
    stream = io.StringIO()
    spinner = Spinner("Working", interval=0.01, stream=stream)
    spinner.start()
    try:
        assert wait_until(lambda: "Working" in stream.getvalue())

        spinner.suspend()
        spinner.suspend()
        spinner.resume()

        settled = stream.getvalue()
        time.sleep(0.08)
        assert stream.getvalue() == settled

        spinner.resume()
        assert wait_until(
            lambda: "Working" in stream.getvalue()[len(settled):]
        )
    finally:
        spinner.stop()


def test_paused_context_manager_and_print():
    stream = io.StringIO()
    spinner = Spinner("Working", interval=0.01, stream=stream)
    spinner.start()
    try:
        assert wait_until(lambda: "Working" in stream.getvalue())

        with spinner.paused():
            settled = stream.getvalue()
            time.sleep(0.05)
            assert stream.getvalue() == settled

        spinner.print("a finished line")

        text = stream.getvalue()
        assert "\x1b[2Ka finished line\n" in text
        # The frame is redrawn after the printed line, on its own
        # carriage-returned segment — not glued to the text.
        assert text.index("a finished line") < text.rindex("Working")
    finally:
        spinner.stop()


def test_long_spinner_messages_are_truncated_to_the_terminal(monkeypatch):
    monkeypatch.setenv("COLUMNS", "30")

    stream = io.StringIO()
    spinner = Spinner("x" * 200, interval=0.01, stream=stream)
    spinner.start()
    try:
        assert wait_until(lambda: stream.getvalue())
        spinner.stop()

        for segment in stream.getvalue().split("\r"):
            assert len(segment) <= 29
    finally:
        spinner.stop()


def test_output_verbosity_is_not_glued_to_the_spinner_line(capsys):
    """End-to-end at the Output layer: a verbosity() call during a
    spinner run suspends the spinner, writes on its own line, and
    the spinner redraws afterwards."""

    before_verbosity = output.verbosity_level
    before_spinner = output.show_spinner
    output.set_verbosity(3)
    output.show_spinner = True
    try:
        with output.spinner("MCPeanut is working"):
            output.verbosity(1, "diagnostic during run")
    finally:
        output.set_verbosity(before_verbosity)
        output.show_spinner = before_spinner

    err = capsys.readouterr().err
    assert "\x1b[2K  v diagnostic during run" in err
    assert err.index("diagnostic during run") < err.rindex("MCPeanut is working")
