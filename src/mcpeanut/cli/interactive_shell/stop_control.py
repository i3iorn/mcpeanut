from __future__ import annotations

import sys
import threading

from mcpeanut.stop import StopRequest

_POLL_INTERVAL = 0.05

ESCAPE_KEY = "\x1b"
ESCAPE_BYTE = b"\x1b"


def _stdin_is_terminal() -> bool:
    try:
        return bool(sys.stdin.isatty())
    except (AttributeError, ValueError, OSError):
        return False


class KeyStopWatcher:
    """Watch the terminal for Escape while a workflow runs.

    Cooperative, not preemptive: pressing Escape sets a StopRequest
    that the running workflow checks at its own safe points, so a
    cancel takes effect between model calls rather than tearing a
    call apart. The watcher exists only while a run is active —
    started just before, stopped right after — so it never competes
    with prompt reading.

    When stdin is not an interactive terminal (a test, a piped run,
    a headless box), the watcher does nothing at all.
    """

    def __init__(self, stop: StopRequest) -> None:
        self._stop = stop
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def watching(self) -> bool:
        return self._thread is not None

    def __enter__(self) -> KeyStopWatcher:
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()

    def start(self) -> None:
        if self._thread is not None:
            return

        if not _stdin_is_terminal():
            return

        self._done.clear()

        self._thread = threading.Thread(
            target=self._run,
            name="mcpeanut-key-stop",
            daemon=True,
        )

        self._thread.start()

    def stop(self) -> None:
        self._done.set()

        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def _run(self) -> None:
        if sys.platform == "win32":
            self._watch_windows()
        else:
            self._watch_posix()

    def _watch_windows(self) -> None:
        import msvcrt

        while not self._done.is_set():
            if msvcrt.kbhit():
                # A bare Escape; arrow/function keys arrive as a
                # two-character sequence (e.g. "\xe0H") and fall
                # through as discarded input, which is fine.
                if msvcrt.getwch() == ESCAPE_KEY:
                    self._stop.request_stop()
                    return
            self._done.wait(_POLL_INTERVAL)

    def _watch_posix(self) -> None:
        import os
        import select
        import termios
        import tty

        fd = sys.stdin.fileno()

        try:
            old_settings = termios.tcgetattr(fd)
        except (termios.error, OSError, ValueError):
            return

        try:
            # Canonical mode buffers a whole line before a program
            # can read it, which would hide a lone Escape until the
            # user pressed Enter. cbreak delivers each keystroke.
            tty.setcbreak(fd)

            while not self._done.is_set():
                readable, _, _ = select.select([fd], [], [], _POLL_INTERVAL)

                if not readable:
                    continue

                data = os.read(fd, 32)

                if ESCAPE_BYTE in data:
                    self._stop.request_stop()
                    return

        except (termios.error, OSError, ValueError):
            return

        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            except (termios.error, OSError, ValueError):
                pass