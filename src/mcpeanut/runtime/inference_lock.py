"""Inference lock: process-wide mutual exclusion for local model execution.

The lock serializes all calls that require the local model GPU/CPU resources.
It is intentionally a single global lock in Phase 1; future phases may
introduce per-model locks when multiple models are loaded.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class LockStats:
    """Runtime statistics for the inference lock."""

    total_acquisitions: int = 0
    total_wait_time_sec: float = 0.0
    current_holder: Optional[str] = None
    held_since: Optional[float] = None


class InferenceLock:
    """Async mutual exclusion lock with statistics and cancellation support.

    This is a single global lock for all local inference. It ensures that
    only one model is active at a time, preventing VRAM OOM on small GPUs.

    Usage:
        lock = InferenceLock()
        async with lock.acquire("planner") as token:
            result = await provider.chat(...)
    """

    def __init__(self) -> None:
        self._lock: Optional[asyncio.Lock] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stats = LockStats()
        self._current_task: Optional[asyncio.Task] = None

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._loop is not loop:
            self._lock = asyncio.Lock()
            self._loop = loop
        return self._lock

    @asynccontextmanager
    async def acquire(self, role: str, *, timeout: Optional[float] = None):
        """Acquire the lock for a named role.

        Args:
            role: Human-readable role name (e.g. "planner", "implementer").
            timeout: Optional max wait time in seconds. If exceeded, raises
                ``asyncio.TimeoutError`` and the lock is not acquired.

        Yields:
            A string token identifying this acquisition (for logging).
        """
        lock = self._get_lock()
        token = f"{role}-{time.monotonic_ns()}"
        start = time.monotonic()
        try:
            if timeout is not None:
                await asyncio.wait_for(lock.acquire(), timeout=timeout)
            else:
                await lock.acquire()
        except asyncio.TimeoutError:
            raise

        self._stats = LockStats(
            total_acquisitions=self._stats.total_acquisitions + 1,
            total_wait_time_sec=self._stats.total_wait_time_sec
            + (time.monotonic() - start),
            current_holder=token,
            held_since=time.monotonic(),
        )
        try:
            yield token
        finally:
            lock.release()
            self._stats = LockStats(
                total_acquisitions=self._stats.total_acquisitions,
                total_wait_time_sec=self._stats.total_wait_time_sec,
                current_holder=None,
                held_since=None,
            )

    def stats(self) -> LockStats:
        """Return a snapshot of current lock statistics."""
        return self._stats

    def is_locked(self) -> bool:
        """Return ``True`` if the lock is currently held."""
        return self._lock is not None and self._lock.locked()


# Process-wide singleton. The scheduler and agent roles should share this.
INFERENCE_LOCK = InferenceLock()
