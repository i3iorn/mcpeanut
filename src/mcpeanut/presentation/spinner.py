"""Terminal progress spinner.

A small animated spinner that lives on one terminal line and
disappears when the operation completes.  Safe to use from any
thread: `update()` can be called from a watcher thread to flip
the message (e.g. to "Stopping...") without waiting for the
workflow to unwind.
"""

from __future__ import annotations

import itertools
import sys
import threading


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

    @property
    def _out(self):
        return self._stream if self._stream is not None else sys.stderr

    def update(self, message: str) -> None:
        """Swap the displayed message on the next animation frame.

        Safe to call from any thread.
        """
        with self._lock:
            self.message = message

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
                message = self.message

            try:
                self._out.write(f"\r{frame} {message}...")
                self._out.flush()
            except (OSError, BrokenPipeError):
                # Stream closed (background daemon, no TTY): stop
                # animating rather than crashing a watcher thread.
                break

            self._stop.wait(self.interval)

    def _clear(self) -> None:
        try:
            self._out.write("\r\033[2K")
            self._out.flush()
        except (OSError, BrokenPipeError):
            pass
