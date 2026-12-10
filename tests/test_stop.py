from __future__ import annotations

import threading

import pytest

from peanut_core.stop import StopRequest, StopRequested


def test_stop_request_starts_not_requested():
    assert not StopRequest().requested


def test_request_stop_flips_the_flag():
    stop = StopRequest()
    stop.request_stop()
    assert stop.requested


def test_raise_if_requested_is_a_noop_until_a_stop_is_requested():
    stop = StopRequest()
    stop.raise_if_requested()


def test_raise_if_requested_raises_after_a_stop_is_requested():
    stop = StopRequest()
    stop.request_stop()

    with pytest.raises(StopRequested):
        stop.raise_if_requested()


def test_requested_is_visible_across_threads():
    """The key watcher sets StopRequest from its own thread while
    the workflow reads it from the main thread; the flag must be
    visible across that boundary."""

    stop = StopRequest()

    def worker() -> None:
        stop.request_stop()

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()

    assert stop.requested


def test_stop_requested_can_carry_a_partial_answer():
    exc = StopRequested(partial_answer="Partially completed")
    assert exc.partial_answer == "Partially completed"


def test_stop_requested_defaults_to_no_partial_answer():
    assert StopRequested().partial_answer is None


def test_on_stop_callbacks_fire_once_on_request():
    """The on-stop hooks (spinner update, provider abort) must run
    exactly once, even if request_stop is called again."""

    stop = StopRequest()

    fired: list[str] = []
    stop.add_on_stop(lambda: fired.append("spinner"))
    stop.add_on_stop(lambda: fired.append("abort"))

    stop.request_stop()
    stop.request_stop()

    assert fired == ["spinner", "abort"]


def test_on_stop_callbacks_are_registered_before_the_stop():
    """Hooks registered after the stop already fired must not run —
    the stop is a point-in-time event, not a subscription carried
    into the next turn."""

    stop = StopRequest()
    stop.request_stop()

    fired: list[str] = []
    stop.add_on_stop(lambda: fired.append("late"))

    assert fired == []