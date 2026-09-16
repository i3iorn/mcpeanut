from __future__ import annotations

import threading


class StopRequested(Exception):
    """Raised cooperatively when a workflow is asked to stop.

    Not a failure: the user pressed an interrupt (e.g. Escape) and
    the run noticed at its next checkpoint. Callers catch it to
    drop back to the prompt rather than report an error, and it must
    never be logged as a crash the way a real exception is.
    """


class StopRequest:
    """A thread-safe cooperative stop flag shared by one run.

    The interactive shell watches the keyboard on one thread while
    the workflow executes on the main thread; this Event-backed flag
    is how the watcher signals the run. Less invasive than trying to
    kill the run's thread mid-provider-call: the workflow checks the
    flag at its own safe points and unwinds cleanly, so a cancel can
    never tear a tool result or model reply in half.
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def request_stop(self) -> None:
        """Ask any in-flight workflow to stop at its next checkpoint."""
        self._event.set()

    @property
    def requested(self) -> bool:
        return self._event.is_set()

    def raise_if_requested(self) -> None:
        """Raise StopRequested if a stop has been requested."""
        if self._event.is_set():
            raise StopRequested()