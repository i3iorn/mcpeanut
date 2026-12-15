"""Filesystem watcher for the mcpeanut background daemon.

Polls configured workspace paths for file changes and dispatches
disturbance-detection jobs when patched files are modified. Uses
plain polling (no inotify/watchdog dependency) so it works on every
platform without extra packages.

Changes are debounced and coalesced per path, then dispatched on a
separate worker thread so the polling loop never blocks on a slow
disturbance callback (which runs validation/alerting). A burst of
saves to the same path produces one callback after that path has
been quiet for ``debounce_seconds``.
"""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from peanut_logging import get_logger

_logger = get_logger(__name__)

# Directories/files that should never trigger a re-validation.
_IGNORE_NAMES = {
    ".git",
    ".mcpeanut_versions",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    "node_modules",
}
_IGNORE_SUFFIXES = {".pyc", ".pyo", ".log", ".tmp", ".swp", ".swo", "~"}


def _ignored(path: Path) -> bool:
    parts = path.parts
    if any(part in _IGNORE_NAMES for part in parts):
        return True
    if path.suffix in _IGNORE_SUFFIXES:
        return True
    return False


class FileWatcher:
    """Polls a set of paths and calls ``on_change`` when files change.

    The watcher runs on daemon threads. It snapshots file modification
    times on each tick and reports any path whose mtime changed since
    the last tick (or that is new/deleted). Callbacks are debounced and
    dispatched from a work queue, not from the polling thread.
    """

    def __init__(
        self,
        *,
        paths: list[str],
        on_change: Callable[[str], None],
        poll_interval: float = 5.0,
        debounce_seconds: float = 0.25,
    ) -> None:
        self.paths = [Path(p).resolve() for p in paths]
        self.on_change = on_change
        self.poll_interval = poll_interval
        self.debounce_seconds = max(0.0, debounce_seconds)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._dispatch_thread: Optional[threading.Thread] = None
        self._mtimes: dict[str, float] = {}
        self._pending: dict[str, float] = {}
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._seed_mtimes()
        self._dispatch_thread = threading.Thread(
            target=self._dispatch_run,
            name="mcpeanut-watcher-dispatch",
            daemon=True,
        )
        self._dispatch_thread.start()
        self._thread = threading.Thread(
            target=self._run, name="mcpeanut-watcher", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._queue.put(None)
        for attr in ("_thread", "_dispatch_thread"):
            thread = getattr(self, attr)
            if thread is not None:
                setattr(self, attr, None)
                thread.join(timeout=2.0)

    @property
    def watching(self) -> bool:
        return self._thread is not None

    # ------------------------------------------------------------------
    # Polling
    # ------------------------------------------------------------------

    def _seed_mtimes(self) -> None:
        """Record initial mtimes without triggering callbacks."""
        self._mtimes = {}
        for path in self.paths:
            self._scan(path, self._mtimes, record_only=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._tick()
                self._flush_due()
            except Exception as exc:  # noqa: BLE001
                _logger.exception(
                    "watcher tick failed",
                    extra={"event": "watcher_tick_error", "error": str(exc)},
                )
            wait = self.poll_interval
            if self._pending:
                wait = min(wait, max(0.05, self.debounce_seconds))
            self._stop.wait(wait)

    def _tick(self) -> None:
        current: dict[str, float] = {}
        for path in self.paths:
            self._scan(path, current)

        changed = [
            str(p)
            for p, mtime in current.items()
            if self._mtimes.get(p) != mtime
        ]
        # Also detect deletions.
        deleted = [str(p) for p in self._mtimes if p not in current]

        self._mtimes = current

        now = time.monotonic()
        for path in set(changed + deleted):
            # Coalesce bursts: restart the quiet-period timer.
            self._pending[path] = now

    def _flush_due(self) -> None:
        if not self._pending:
            return
        now = time.monotonic()
        due = [
            path
            for path, scheduled in self._pending.items()
            if now - scheduled >= self.debounce_seconds
        ]
        for path in due:
            self._pending.pop(path, None)
            self._queue.put(path)

    def _dispatch_run(self) -> None:
        while True:
            path = self._queue.get()
            if path is None:
                return
            if self._stop.is_set():
                return
            try:
                self.on_change(path)
            except Exception as exc:  # noqa: BLE001
                _logger.exception(
                    "watcher callback failed",
                    extra={
                        "event": "watcher_callback_error",
                        "path": path,
                        "error": str(exc),
                    },
                )

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def _scan(
        self,
        path: Path,
        into: dict[str, float],
        *,
        record_only: bool = False,
    ) -> None:
        if not path.exists():
            return
        if path.is_file():
            if not _ignored(path):
                try:
                    into[str(path)] = path.stat().st_mtime
                except OSError:
                    pass
            return
        if path.is_dir():
            try:
                entries = list(path.iterdir())
            except OSError:
                return
            for entry in entries:
                if _ignored(entry):
                    continue
                self._scan(entry, into, record_only=record_only)

    # ------------------------------------------------------------------
    # Path management
    # ------------------------------------------------------------------

    def add_path(self, path: str) -> None:
        resolved = Path(path).resolve()
        if resolved not in self.paths:
            self.paths.append(resolved)

    def remove_path(self, path: str) -> None:
        resolved = Path(path).resolve()
        self.paths = [p for p in self.paths if p != resolved]
