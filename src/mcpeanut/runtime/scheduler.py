"""Inference scheduler: queue, priority, and concurrency control for model execution.

The scheduler separates inference concurrency (model execution) from execution
concurrency (file I/O, tests, search, etc.) and enforces a single active
inference request at a time for local models.

Future phases may add model switching, multi-model support, and memory-aware
loading/unloading.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

from mcpeanut.runtime.inference_lock import InferenceLock, INFERENCE_LOCK


class InferencePriority(Enum):
    """Priority levels for inference requests.

    Higher values run first when queued. CRITICAL is for user-facing
    interactive requests; BACKGROUND for pre-indexing, trajectory collection.
    """

    BACKGROUND = 0
    NORMAL = 50
    HIGH = 75
    CRITICAL = 100


@dataclass(frozen=True)
class InferenceRequest:
    """A single inference request submitted to the scheduler.

    The frozen dataclass ensures the request is immutable once enqueued.
    """

    role: str
    coro_factory: Callable[[], Any]  # zero-arg callable returning awaitable
    priority: InferencePriority = InferencePriority.NORMAL
    timeout: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    _enqueued_at: float = field(init=False, compare=False)
    _sort_key: tuple = field(init=False, compare=True)

    def __post_init__(self) -> None:
        now = time.monotonic()
        object.__setattr__(self, "_enqueued_at", now)
        # Negative priority so higher priority sorts first; then FIFO by timestamp
        object.__setattr__(self, "_sort_key", (-self.priority.value, now))

    def __lt__(self, other: "InferenceRequest") -> bool:
        # PriorityQueue compares objects; delegate to _sort_key so higher
        # priority values dequeue first (negative so ascending order works).
        return self._sort_key < other._sort_key


@dataclass(frozen=True)
class InferenceResult:
    """Result of a completed inference request."""

    request: InferenceRequest
    result: Any
    duration_sec: float
    started_at: float
    completed_at: float
    error: Optional[BaseException] = None

    @property
    def success(self) -> bool:
        return self.error is None


class InferenceScheduler:
    """Central scheduler for local model inference.

    Guarantees:
    - At most one active local inference at a time (global lock).
    - Requests are dequeued by priority, then FIFO.
    - Timeouts are enforced per-request.
    - Statistics are collected for tuning.

    Usage:
        scheduler = InferenceScheduler()
        result = await scheduler.submit(request)
        # or use the context manager:
        async with scheduler.reserve("planner") as token:
            result = await provider.chat(...)
    """

    def __init__(
        self,
        lock: Optional[InferenceLock] = None,
        default_timeout: float = 120.0,
    ) -> None:
        self._lock = lock or INFERENCE_LOCK
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._queue: Optional[asyncio.PriorityQueue[InferenceRequest]] = None
        self._worker_task: Optional[asyncio.Task] = None
        self._results: list[InferenceResult] = []
        self._default_timeout = default_timeout
        self._shutdown: Optional[asyncio.Event] = None
        self._stats = {
            "submitted": 0,
            "completed": 0,
            "failed": 0,
            "timed_out": 0,
            "total_queue_time_sec": 0.0,
            "total_exec_time_sec": 0.0,
        }

    def _ensure_loop_primitives(self) -> tuple[asyncio.PriorityQueue[InferenceRequest], asyncio.Event]:
        loop = asyncio.get_running_loop()
        if self._loop is not loop or self._queue is None or self._shutdown is None:
            self._loop = loop
            self._queue = asyncio.PriorityQueue()
            self._shutdown = asyncio.Event()
            self._worker_task = None
        return self._queue, self._shutdown

    async def start(self) -> None:
        """Start the background worker that drains the queue."""
        _, shutdown = self._ensure_loop_primitives()
        if self._worker_task is not None and not self._worker_task.done():
            return
        shutdown.clear()
        self._worker_task = asyncio.create_task(self._run_worker())

    async def stop(self, *, drain: bool = True) -> None:
        """Stop the worker.

        Args:
            drain: If True, wait for queued requests to complete. If False,
                cancel the worker immediately (queued requests are dropped).
        """
        if self._shutdown is not None:
            self._shutdown.set()
        if self._worker_task is not None:
            if not drain:
                self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        self._worker_task = None

    async def submit(
        self,
        request: InferenceRequest,
        *,
        wait: bool = True,
    ) -> Optional[InferenceResult]:
        """Submit a request to the queue.

        Args:
            request: The inference request.
            wait: If True (default), wait for the result. If False, return
                immediately and the caller must poll or use callbacks.

        Returns:
            The InferenceResult if ``wait`` is True, otherwise None.
        """
        queue, shutdown = self._ensure_loop_primitives()
        await queue.put(request)
        self._stats["submitted"] += 1
        # Auto-start the worker on first submit for convenience.
        if not self._worker_task or self._worker_task.done():
            await self.start()

        if not wait:
            return None

        # Poll for our result (simple but works for Phase 1).
        # Future: add a future per request for direct await.
        while True:
            if shutdown.is_set():
                raise RuntimeError("Scheduler shutdown")
            for res in self._results:
                if res.request is request:
                    self._results.remove(res)
                    return res
            await asyncio.sleep(0.05)

    @asynccontextmanager
    async def reserve(self, role: str, *, timeout: Optional[float] = None):
        """Reserve the inference lock directly (bypasses queue).

        Use this when you already know you want to execute inference now
        and want to hold the lock across multiple calls.

        Args:
            role: Role name for logging/stats.
            timeout: Max wait time for the lock.

        Yields:
            A token string identifying this reservation.
        """
        async with self._lock.acquire(role, timeout=timeout) as token:
            yield token

    def _record_result(self, result: InferenceResult) -> None:
        self._results.append(result)
        if result.success:
            self._stats["completed"] += 1
        else:
            self._stats["failed"] += 1
            if isinstance(result.error, asyncio.TimeoutError):
                self._stats["timed_out"] += 1
        self._stats["total_queue_time_sec"] += max(
            0.0, result.started_at - result.request._enqueued_at
        )
        self._stats["total_exec_time_sec"] += result.duration_sec

    async def _run_worker(self) -> None:
        """Background worker: dequeue requests and execute them."""
        queue, shutdown = self._ensure_loop_primitives()
        while not shutdown.is_set():
            try:
                # Wait for a request with a short timeout to check shutdown
                try:
                    request = await asyncio.wait_for(
                        queue.get(), timeout=0.5
                    )
                except asyncio.TimeoutError:
                    continue

                started_at = time.monotonic()
                try:
                    # Execute under the global inference lock
                    async with self._lock.acquire(
                        request.role, timeout=request.timeout
                    ):
                        exec_start = time.monotonic()
                        result = await request.coro_factory()
                        duration = time.monotonic() - exec_start
                except BaseException as e:
                    duration = time.monotonic() - started_at
                    result = InferenceResult(
                        request=request,
                        result=None,
                        duration_sec=duration,
                        started_at=started_at,
                        completed_at=time.monotonic(),
                        error=e,
                    )
                else:
                    result = InferenceResult(
                        request=request,
                        result=result,
                        duration_sec=duration,
                        started_at=started_at,
                        completed_at=time.monotonic(),
                    )
                self._record_result(result)
                queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception:
                # Log and continue — the worker must not die
                pass

    def stats(self) -> dict[str, Any]:
        """Return current scheduler statistics."""
        return {
            **self._stats,
            "queue_size": self._queue.qsize() if self._queue is not None else 0,
            "worker_alive": self._worker_task is not None
            and not self._worker_task.done(),
        }

    def clear_results(self) -> None:
        """Clear completed results (for memory management in long runs)."""
        self._results.clear()


# Process-wide singleton. The agent loop and coding engine should share this.
INFERENCE_SCHEDULER = InferenceScheduler()