from __future__ import annotations

import sys
import threading

from peanut_core.stop import StopRequest

_POLL_INTERVAL = 0.05
_WAITING_MSG_DELAY = 2.0
_WAITING_MSG = "Waiting for the current request to finish..."

ESCAPE_KEY = "\x1b"
ESCAPE_BYTE = b"\x1b"

_KEY_NAMES = {
    "escape": ESCAPE_KEY,
    "esc": ESCAPE_KEY,
    "ctrl-c": "\x03",
    "ctrl-d": "\x04",
    "ctrl-g": "\x07",
}


def _resolve_stop_key(name_or_char: str) -> str:
    """Turn a config value into the single character to watch for.

    Accepts a friendly key name ("escape", "ctrl-c") or a raw
    one-character string; anything multi-character that isn't a
    known name is rejected rather than silently watching nothing.
    """

    resolved = _KEY_NAMES.get(name_or_char.strip().lower())

    if resolved is not None:
        return resolved

    if len(name_or_char) == 1:
        return name_or_char

    raise ValueError(
        f"Invalid stop key {name_or_char!r}: use a key name "
        f"({', '.join(sorted(_KEY_NAMES))}) or a single character."
    )


def _stdin_is_terminal() -> bool:
    try:
        return bool(sys.stdin.isatty())
    except (AttributeError, ValueError, OSError):
        return False


class KeyStopWatcher:
    """Watch the terminal for the stop key while a workflow runs.

    Cooperative, not preemptive: pressing the stop key sets a
    StopRequest that the running workflow checks at its own safe
    points, so a cancel takes effect between model calls rather than
    tearing a call apart. The watcher exists only while a run is
    active — started just before, stopped right after — so it never
    competes with prompt reading.

    When stdin is not an interactive terminal (a test, a piped run,
    a headless box), the watcher does nothing at all.
    """

    def __init__(self, stop: StopRequest, stop_key: str = "escape") -> None:
        self._stop = stop
        self._stop_key = _resolve_stop_key(stop_key)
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
                # A bare stop key; arrow/function keys arrive as a
                # two-character sequence (e.g. "\xe0H") and fall
                # through as discarded input, which is fine.
                if msvcrt.getwch() == self._stop_key:
                    self._request_stop_and_announce_waiting()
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
            # can read it, which would hide a lone stop key until the
            # user pressed Enter. cbreak delivers each keystroke.
            tty.setcbreak(fd)

            while not self._done.is_set():
                readable, _, _ = select.select([fd], [], [], _POLL_INTERVAL)

                if not readable:
                    continue

                data = os.read(fd, 32)

                if self._stop_key.encode("utf-8") in data:
                    self._request_stop_and_announce_waiting()
                    return

        except (termios.error, OSError, ValueError):
            return

        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            except (termios.error, OSError, ValueError):
                pass

    def _request_stop_and_announce_waiting(self) -> None:
        """Set the stop flag and let the user know the run is winding down.

        The stop is cooperative: an in-flight model call won't notice
        until its next checkpoint, which can take a while. If the run
        hasn't finished within a couple of seconds, print once that
        the stop was heard and the request is finishing, so the user
        doesn't think the program froze.
        """

        self._stop.request_stop()

        if self._thread is None:
            # Watching directly (a unit test, or a run bound to no
            # thread): there is no live workflow to wait for.
            return

        def announce() -> None:
            if self._done.wait(_WAITING_MSG_DELAY):
                return

            sys.stderr.write(f"\r{_WAITING_MSG}\n")
            sys.stderr.flush()

        # Daemon: it may still be waiting when the run finishes, and
        # must never hold up process exit.
        threading.Thread(
            target=announce,
            name="mcpeanut-waiting-announce",
            daemon=True,
        ).start()