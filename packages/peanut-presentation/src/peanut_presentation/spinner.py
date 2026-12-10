"""Terminal progress spinner.

A small animated spinner that lives on one terminal line and
disappears when the operation completes.  Safe to use from any
thread: `update()` can be called from a watcher thread to flip
the message (e.g. to "Stopping...") without waiting for the
workflow to unwind.
"""

from __future__ import annotations

import contextlib
import itertools
import shutil
import sys
import threading
from collections.abc import Iterator


class Spinner:
    """
    Usage:

        with Spinner("Thinking"):
            ...

    The spinner stays on one terminal line and disappears when
    the operation completes.
    """

    FRAMES = (
        "⠋",
        "⠙",
        "⠹",
        "⠸",
        "⠼",
        "⠴",
        "⠦",
        "⠧",
        "⠇",
        "⠏",
    )

    def __init__(
        self,
        message: str = "Thinking",
        interval: float = 0.07,
        stream: object | None = None,
    ):
        if interval <= 0:
            raise ValueError("interval must be greater than zero")

        self.message = message
        self.interval = interval
        self._stream = stream

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        # Depth-counted so nested suspends (or a suspend from inside
        # an already-suspended write) compose: the animation only
        # resumes once the outermost resume() runs.
        self._suspend_depth = 0

    @property
    def _out(self):
        return self._stream if self._stream is not None else sys.stderr
    def update(self, message: str) -> None:
        """Swap the displayed message on the next animation frame.

        Safe to call from any thread.
        """

        with self._lock:
            self.message = message

    def suspend(self) -> None:
        """Stop animating and clear the spinner line.

        Call this around any other output written to the same
        stream: the spinner redraws with carriage returns and no
        newline, so output emitted while it runs is glued onto the
        spinner's line (``⠋ Working...  v some log line``) and the
        next frame overwrites part of it. Suspending clears the
        line under the same lock the animation thread writes with,
        so the two can never interleave mid-write. Safe to call
        from any thread, and nestable.
        """

        with self._lock:
            self._suspend_depth += 1
            if self._suspend_depth == 1:
                self._clear_locked()

    def resume(self) -> None:
        """End a :meth:`suspend` and redraw the spinner.

        The outermost resume redraws the current frame immediately
        so the line reappears without waiting for the next tick.
        """

        with self._lock:
            if self._suspend_depth > 0:
                self._suspend_depth -= 1
            if self._suspend_depth == 0 and self._thread is not None:
                self._draw_locked(self._current_frame())

    @contextlib.contextmanager
    def paused(self) -> Iterator["Spinner"]:
        """Context manager form of suspend/resume."""

        self.suspend()
        try:
            yield self
        finally:
            self.resume()

    def print(self, text: str = "") -> None:
        """Print a line above the spinner, then redraw it.

        Convenience wrapper for the common case: suspend, write one
        block to the spinner's stream, resume.
        """

        with self.paused():
            try:
                print(text, file=self._out)
            except (OSError, BrokenPipeError, UnicodeEncodeError):
                pass

    def __enter__(self) -> "Spinner":
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()

    def start(self) -> None:
        if self._thread is not None:
            return

        self._stop.clear()

        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
        )

        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

        if self._thread is not None:
            self._thread.join()
            self._thread = None

        self._clear()

    def _run(self) -> None:
        for frame in itertools.cycle(self.FRAMES):
            if self._stop.is_set():
                break

            with self._lock:
                self._current_frame_value = frame
                if self._suspend_depth == 0 and not self._draw_locked(frame):
                    # Stream closed (background daemon, no TTY): stop
                    # animating rather than crashing a watcher thread.
                    return

            self._stop.wait(self.interval)

    def _current_frame(self) -> str:
        return getattr(self, "_current_frame_value", self.FRAMES[0])

    def _draw_locked(self, frame: str) -> bool:
        """Write one animation frame. Caller must hold ``_lock``."""

        text = f"{frame} {self.message}..."
        # A frame wider than the terminal wraps onto a second line,
        # and the next \r redraw then scrolls instead of overwriting.
        columns = shutil.get_terminal_size(fallback=(80, 24)).columns
        budget = max(10, columns - 1)
        if len(text) > budget:
            text = text[: budget - 3] + "..."

        try:
            self._out.write(f"\r{text}")
            self._out.flush()
        except (OSError, BrokenPipeError):
            return False
        return True

    def _clear(self) -> None:
        with self._lock:
            self._clear_locked()

    def _clear_locked(self) -> None:
        try:
            self._out.write("\r\033[2K")
            self._out.flush()
        except (OSError, BrokenPipeError):
            pass
