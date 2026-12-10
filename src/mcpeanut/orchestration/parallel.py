from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, TypeVar

from peanut_core.stop import StopRequest

from peanut_logging import get_logger

_logger = get_logger("orchestration.parallel")

# ============================================================
# Parallel step execution (Part 2.7)
# ============================================================
#
# A simple worker-pool wrapper: run `fn` over every item
# concurrently (bounded by max_workers), and reassemble results
# in the original item order regardless of completion order.
#
# When a `stop` is supplied, items are dispatched lazily: once a
# stop has been requested, no further items start, but items that
# are already running are allowed to finish (threads can't be
# pulled). The results list stays aligned with `items` — items
# that were never dispatched come out as None.
#

T = TypeVar("T")
R = TypeVar("R")


def run_parallel(
    items: list[T],
    fn: Callable[[T], R],
    *,
    max_workers: int,
    stop: StopRequest | None = None,
) -> list[R | None]:
    """Run fn(item) for every item concurrently, preserving order.

    Returns the results in input order. When a stop is requested
    partway through a batch, already-started items complete but no
    new ones are dispatched; their slots come back as None.
    """

    if not items:
        return []

    if len(items) == 1:
        return [fn(items[0])]

    workers = min(max_workers, len(items))

    _logger.debug(
        "Running items in parallel.",
        extra={
            "event": "run_parallel_started",
            "item_count": len(items),
            "workers": workers,
        },
    )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures: dict[int, Future] = {}

        for index, item in enumerate(items):
            if stop is not None and stop.requested:
                break

            futures[index] = pool.submit(fn, item)

        results: list[R | None] = [None] * len(items)

        # Collect in input order; futures already submitted complete
        # via the executor's shutdown(wait=True) on context exit.
        for index, future in futures.items():
            results[index] = future.result()

        return results