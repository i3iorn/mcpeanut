from __future__ import annotations

import threading

from mcpeanut.orchestration.parallel import run_parallel
from peanut_core.stop import StopRequest


def test_run_parallel_preserves_input_order():
    def fn(x: int) -> int:
        return x * 2

    assert run_parallel([1, 2, 3], fn, max_workers=3) == [2, 4, 6]


def test_run_parallel_returns_early_for_an_empty_list():
    def fn(x):
        raise AssertionError("fn must not be called")

    assert run_parallel([], fn, max_workers=4) == []


def test_pre_requested_stop_dispatches_nothing():
    """A stop that lands before the batch starts means no new work is
    dispatched at all — every slot comes back None and stays aligned
    with `items`."""

    stop = StopRequest()
    stop.request_stop()

    calls: list[str] = []

    def fn(name: str) -> str:
        calls.append(name)
        return name

    results = run_parallel(["a", "b", "c"], fn, max_workers=2, stop=stop)

    assert results == [None, None, None]
    assert calls == []


def test_stop_after_submission_still_completes_started_items():
    """Threads can't be pulled, so items already dispatched when a stop
    lands must be allowed to finish — and their results come back in
    input order, not dropped."""

    stop = StopRequest()
    started = threading.Event()

    def fn(name: str) -> str:
        if name == "a":
            started.set()
        return name

    holder: dict[str, object] = {}

    def run() -> None:
        holder["results"] = run_parallel(
            ["a", "b"], fn, max_workers=2, stop=stop
        )

    thread = threading.Thread(target=run)
    thread.start()

    assert started.wait(timeout=5)

    stop.request_stop()

    thread.join(timeout=5)

    assert holder["results"][0] == "a"  # "a" was started before stop
    # "b" may or may not have been submitted before the stop
    # landed, depending on timing; what's guaranteed is that
    # started items finish and unsubmitted slots become None.
    assert holder["results"][1] in ("b", None)