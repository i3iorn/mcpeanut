from __future__ import annotations

import sys
import threading
import time


class ProgressBar:
    """
    Small terminal progress bar.

    The progress bar is rendered on a single terminal line and
    continuously updated in-place.

    Usage:

        with ProgressBar("Downloading", total=100) as progress:
            for i in range(100):
                do_work()
                progress.update(i + 1)

    The bar can also be used without a context manager:

        progress = ProgressBar("Working", total=100)
        progress.start()

        ...
        progress.update(50)

        progress.stop()
    """

    FILLED = "█"
    EMPTY = "░"

    def __init__(
        self,
        message: str = "Working",
        total: int | float = 100,
        *,
        width: int = 30,
        interval: float = 0.05,
    ):
        if total <= 0:
            raise ValueError("total must be greater than zero")

        if width < 1:
            raise ValueError("width must be at least 1")

        if interval <= 0:
            raise ValueError("interval must be greater than zero")

        self.message = message
        self.total = total
        self.width = width
        self.interval = interval

        self._current: int | float = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "ProgressBar":
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start rendering the progress bar."""
        if self._thread is not None:
            return

        self._stop.clear()

        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
        )

        self._thread.start()

    def stop(self) -> None:
        """Stop rendering and clear the progress line."""
        self._stop.set()

        if self._thread is not None:
            self._thread.join()
            self._thread = None

        self._clear()

    # ------------------------------------------------------------------
    # Progress
    # ------------------------------------------------------------------

    def update(self, current: int | float) -> None:
        """Set the current progress value."""
        with self._lock:
            self._current = min(
                max(current, 0),
                self.total,
            )

    def increment(self, amount: int | float = 1) -> None:
        """Increment progress by ``amount``."""
        with self._lock:
            self._current = min(
                self._current + amount,
                self.total,
            )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            self._render()
            self._stop.wait(self.interval)

    def _render(self) -> None:
        with self._lock:
            current = self._current

        ratio = current / self.total
        ratio = min(max(ratio, 0.0), 1.0)

        filled = round(self.width * ratio)
        empty = self.width - filled

        bar = (
            self.FILLED * filled
            + self.EMPTY * empty
        )

        percentage = ratio * 100

        line = (
            f"{self.message} "
            f"[{bar}] "
            f"{percentage:3.0f}%"
        )

        sys.stderr.write(f"\r{line}")
        sys.stderr.flush()

    def _clear(self) -> None:
        """Clear the current terminal line."""
        sys.stderr.write("\r\033[2K")
        sys.stderr.flush()
