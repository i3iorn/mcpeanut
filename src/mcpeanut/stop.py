from __future__ import annotations

import threading
from collections.abc import Callable


class StopRequested(Exception):
    """Raised cooperatively when a workflow is asked to stop.

    Not a failure: the user pressed an interrupt (e.g. Escape) and
    the run noticed at its next checkpoint. Callers catch it to
    drop back to the prompt rather than report an error, and it must
    never be logged as a crash the way a real exception is.

    `partial_answer`, when set, carries whatever the run had already
    gathered before the stop landed (workflow-dependent — an
    orchestrated run reports the step results completed so far so
    they aren't lost).
    """

    def __init__(self, *, partial_answer: str | None = None) -> None:
        super().__init__("Stop requested.")
        self.partial_answer = partial_answer


class StopRequest:
    """A thread-safe cooperative stop flag shared by one run.

    The interactive shell watches the keyboard on one thread while
    the workflow executes on the main thread; this Event-backed flag
    is how the watcher signals the run. Less invasive than trying to
    kill the run's thread mid-provider-call: the workflow checks the
    flag at its own safe points and unwinds cleanly, so a cancel can
    never tear a tool result or model reply in half.

    `on_stop`, when set, is invoked once from the thread that
    requested the stop (the watcher thread, not the workflow thread).
    The workflow uses it for instant user feedback — e.g. switching
    the spinner to "Stopping..." the moment Escape is pressed,
    before the next checkpoint unwinds the run.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._stop_called = False
        self._lock = threading.Lock()
        self._on_stop: list[Callable[[], None]] = []

    def add_on_stop(self, callback: Callable[[], None]) -> None:
        """Register a hook invoked once when the stop lands.

        Hooks run on the requesting thread (the watcher thread) as
        soon as request_stop() is called, so they must be quick and
        must not touch the workflow's data structures. The workflow
        registers e.g. a spinner update and a provider-call abort.
        """

        with self._lock:
            self._on_stop.append(callback)

    def request_stop(self) -> None:
        """Ask any in-flight workflow to stop at its next checkpoint."""
        with self._lock:
            if self._stop_called:
                return
            self._stop_called = True
            callbacks = list(self._on_stop)

        self._event.set()

        for callback in callbacks:
            callback()

    @property
    def requested(self) -> bool:
        return self._event.is_set()

    def raise_if_requested(self) -> None:
        """Raise StopRequested if a stop has been requested."""
        if self._event.is_set():
            raise StopRequested()