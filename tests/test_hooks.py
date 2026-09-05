from __future__ import annotations

import threading
import time

import pytest

from mcpeanut.hooks.core.engine import HookEngine
from mcpeanut.hooks.model.context import HookRequest, HookSpec
from mcpeanut.hooks.model.listener import ListenerSpec
from mcpeanut.hooks.registry.hooks import HookRegistry
from mcpeanut.hooks.registry.listeners import ListenerRegistry


@pytest.fixture
def engine():
    """A fresh engine per test.

    The package-level HOOKS/LISTENERS/ENGINE singletons are global
    mutable state, so tests build their own rather than leaking
    registrations into each other.
    """

    return HookEngine(HookRegistry(), ListenerRegistry())


def register(engine, hook_name="h", **listener_kwargs):
    engine._hooks.register_hook(HookSpec(name=hook_name, location="test"))

    calls = []
    spec = ListenerSpec(
        name=listener_kwargs.pop("name", "listener"),
        callable=listener_kwargs.pop(
            "callable", lambda ctx: calls.append(1) or "ok"
        ),
        **listener_kwargs,
    )
    engine._listeners.add_listener(hook_name, spec)

    return calls, spec


# ============================================================
# #19 — unregistered hook names
# ============================================================

def test_firing_an_unregistered_hook_is_a_noop_not_a_crash(engine):
    """Regression lock: get_hook() returns None for an unknown
    name and _create_context() then dereferenced it (`hook.name`),
    so a typo — or a hook fired before its registration ran — raised
    AttributeError out of the engine's only public entry point."""

    result = engine.fire(HookRequest(hook_name="does-not-exist"))

    assert result == {"results": [], "state_diff": {}, "routes": {}, "audit": []}


def test_an_unregistered_hook_still_releases_the_recursion_guard(engine):
    """The early return happens inside the try, so guard.exit() must
    still run in the finally — otherwise depth would leak and
    eventually wedge the guard shut."""

    for _ in range(20):
        engine.fire(HookRequest(hook_name="does-not-exist"))

    assert engine._local.global_depth == 0


# ============================================================
# #20 — thread-local state
# ============================================================

def test_engine_state_is_per_thread(engine):
    """Regression lock: `_local` was a plain object, so the
    recursion depth counters and listener stack were shared by
    every thread despite the name.

    Checked by writing a distinct marker per thread and holding
    every thread alive at a barrier while each reads back what it
    can see. Comparing id() instead would be unsound: once a
    thread ends its locals are freed and CPython readily reuses
    the address for the next thread's dict.
    """

    thread_count = 3
    barrier = threading.Barrier(thread_count)
    seen = {}

    def worker(index):
        engine._ensure_local()
        engine._local.hook_depth[f"thread-{index}"] = index

        # Every thread has now written; nothing has exited, so all
        # the thread-local slices are alive at the same time.
        barrier.wait(timeout=5)

        seen[index] = set(engine._local.hook_depth)

    threads = [
        threading.Thread(target=worker, args=(i,))
        for i in range(thread_count)
    ]
    [t.start() for t in threads]
    [t.join() for t in threads]

    assert seen == {
        index: {f"thread-{index}"} for index in range(thread_count)
    }, "one thread saw another thread's hook_depth entries"


def test_concurrent_fires_do_not_inflate_each_others_depth(engine):
    """With shared counters, parallel unrelated fires added up and
    could trip MAX_GLOBAL_DEPTH spuriously."""

    register(engine)

    results = []

    def worker():
        for _ in range(50):
            results.append(engine.fire(HookRequest(hook_name="h")))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]

    # Every fire must have actually run the listener rather than
    # being refused by a guard that drifted.
    assert all(r["results"] == ["ok"] for r in results)
    assert len(results) == 200


# ============================================================
# #21 — defaults and silent timeouts
# ============================================================

def test_a_default_listener_keeps_running_indefinitely(engine):
    """Regression lock: `ttl` defaulted to 2, so a listener
    registered with defaults ran exactly twice and was then
    silently refused forever — despite `lifetime` defaulting to
    PERSISTENT."""

    calls, _ = register(engine)

    for _ in range(10):
        engine.fire(HookRequest(hook_name="h"))

    assert len(calls) == 10


def test_an_explicit_ttl_is_still_honoured(engine):
    """A finite ttl is opt-in, not gone."""

    calls, _ = register(engine, ttl=2)

    for _ in range(5):
        engine.fire(HookRequest(hook_name="h"))

    assert len(calls) == 2


def test_the_default_timeout_allows_a_listener_to_do_real_work(engine):
    """The default was 0.01s — 10ms — which essentially any real
    listener blew through."""

    calls: list[int] = []

    def slow_listener(ctx):
        time.sleep(0.05)
        calls.append(1)
        return "ok"

    register(engine, callable=slow_listener)

    result = engine.fire(HookRequest(hook_name="h"))

    assert len(calls) == 1
    assert result["results"] == ["ok"]


def test_a_timed_out_listener_is_recorded_rather_than_silently_dropped(engine):
    """Regression lock: on timeout the result was discarded with no
    log, no error_count bump, and an audit entry that looked like a
    clean run — the worst kind of failure to debug."""

    _, spec = register(
        engine,
        callable=lambda ctx: time.sleep(0.5),
        timeout_seconds=0.05,
    )

    request = HookRequest(hook_name="h")
    engine.fire(request)

    assert spec.error_count == 1
    exceptions = request.metadata.get("exceptions", [])
    assert exceptions, "the timeout was not recorded anywhere"
    assert "timed out" in exceptions[0]["error"]
    assert exceptions[0]["listener"] == "listener"
