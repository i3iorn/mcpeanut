"""Periodic scheduler for the mcpeanut background daemon.

Runs a callback on a fixed interval on a daemon thread, with optional
jitter to avoid synchronized wakeups. Overlapping invocations are
prevented with a non-blocking guard.
"""

from __future__ import annotations

import random
import threading
from typing import Callable, Optional

from peanut_logging import get_logger

_logger = get_logger(__name__)


class TaskScheduler:
    """Runs a callback on a fixed interval on a daemon thread."""

    def __init__(
        self,
        *,
        callback: Callable[[], None],
        interval: float = 300.0,  # 5 minutes default
        jitter: float = 0.0,
    ) -> None:
        self.callback = callback
        self.interval = interval
        self.jitter = max(0.0, jitter)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._callback_lock = threading.Lock()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="mcpeanut-scheduler", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            thread, self._thread = self._thread, None
            thread.join(timeout=2.0)

    @property
    def running(self) -> bool:
        return self._thread is not None

    def _run(self) -> None:
        while not self._stop.is_set():
            if self._callback_lock.acquire(blocking=False):
                try:
                    self.callback()
                except Exception as exc:  # noqa: BLE001
                    _logger.exception(
                        "scheduler callback failed",
                        extra={
                            "event": "scheduler_callback_error",
                            "error": str(exc),
                        },
                    )
                finally:
                    self._callback_lock.release()
            else:
                _logger.warning(
                    "skipping scheduler tick; previous callback still running",
                    extra={"event": "scheduler_tick_skipped"},
                )
            delay = self.interval
            if self.jitter:
                delay += random.uniform(0.0, self.jitter)
            self._stop.wait(delay)
