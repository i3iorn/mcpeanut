from __future__ import annotations

import itertools
import sys
import threading


class Spinner:
    """
    Small terminal spinner.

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
    ):
        if interval <= 0:
            raise ValueError("interval must be greater than zero")

        self.message = message
        self.interval = interval

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def update(self, message: str) -> None:
        """Swap the displayed message on the next animation frame.

        Safe to call from any thread — the watcher thread uses this
        to flip the spinner to "Stopping..." the moment the user
        asks, without waiting for the workflow to unwind.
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

            sys.stderr.write(
                f"\r{frame} {message}..."
            )
            sys.stderr.flush()

            self._stop.wait(self.interval)

    def _clear(self) -> None:
        sys.stderr.write("\r\033[2K")
        sys.stderr.flush()
