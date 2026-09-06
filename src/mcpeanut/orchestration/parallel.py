from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, TypeVar

from ..logging import get_logger

_logger = get_logger("orchestration.parallel")

# ============================================================
# Parallel step execution (Part 2.7)
# ============================================================
#
# A simple worker-pool wrapper: run `fn` over every item
# concurrently (bounded by max_workers), and reassemble results
# in the original item order regardless of completion order.
#

T = TypeVar("T")
R = TypeVar("R")


def run_parallel(
    items: list[T],
    fn: Callable[[T], R],
    *,
    max_workers: int,
) -> list[R]:
    """Run fn(item) for every item concurrently, preserving order."""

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
        # map() preserves input order in its output, even though
        # execution completes out of order.
        return list(pool.map(fn, items))
