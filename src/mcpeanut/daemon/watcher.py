"""Filesystem watcher for the mcpeanut background daemon.

Polls configured workspace paths for file changes and dispatches
disturbance-detection jobs when patched files are modified.  Uses
plain polling (no inotify/watchdog dependency) so it works on every
platform without extra packages.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Optional

from mcpeanut.logging import get_logger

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

    The watcher runs on a daemon thread.  It snapshots file modification
    times on each tick and reports any path whose mtime changed since
    the last tick (or that is new/deleted).  Only Python source files
    and text-like files are considered; binaries and cache directories
    are skipped.
    """

    def __init__(
        self,
        *,
        paths: list[str],
        on_change: Callable[[str], None],
        poll_interval: float = 5.0,
    ) -> None:
        self.paths = [Path(p).resolve() for p in paths]
        self.on_change = on_change
        self.poll_interval = poll_interval
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._mtimes: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._seed_mtimes()
        self._thread = threading.Thread(
            target=self._run, name="mcpeanut-watcher", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            thread, self._thread = self._thread, None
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
            except Exception as exc:  # noqa: BLE001
                _logger.exception(
                    "watcher tick failed",
                    extra={"event": "watcher_tick_error", "error": str(exc)},
                )
            self._stop.wait(self.poll_interval)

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

        for path in changed + deleted:
            self.on_change(path)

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
