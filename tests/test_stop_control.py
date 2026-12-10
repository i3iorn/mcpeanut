from __future__ import annotations

import sys

import pytest

from mcpeanut.cli.interactive_shell import stop_control
from peanut_core.stop import StopRequest


def test_watcher_does_nothing_when_stdin_is_not_a_terminal(monkeypatch):
    """The watcher must be inert anywhere there is no interactive
    terminal to press Escape on — most importantly the test suite,
    which runs with stdin captured."""

    monkeypatch.setattr(stop_control, "_stdin_is_terminal", lambda: False)

    watcher = stop_control.KeyStopWatcher(StopRequest())

    with watcher:
        assert not watcher.watching

    assert not watcher.watching


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows console branch of the key watcher",
)
def test_windows_key_watcher_requests_stop_on_escape(monkeypatch):
    import msvcrt

    presses = iter([stop_control.ESCAPE_KEY])

    monkeypatch.setattr(msvcrt, "kbhit", lambda: True)
    monkeypatch.setattr(msvcrt, "getwch", lambda: next(presses))

    stop = StopRequest()
    watcher = stop_control.KeyStopWatcher(stop)

    watcher._watch_windows()

    assert stop.requested


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows console branch of the key watcher",
)
def test_windows_key_watcher_ignores_other_keys(monkeypatch):
    """A stray ordinary keystroke while a run is in flight is real
    input, not a stop request — it should be consumed and discarded
    without cancelling the workflow."""

    import msvcrt

    presses = iter(["a", "b", stop_control.ESCAPE_KEY])

    monkeypatch.setattr(msvcrt, "kbhit", lambda: True)
    monkeypatch.setattr(msvcrt, "getwch", lambda: next(presses))

    stop = StopRequest()
    watcher = stop_control.KeyStopWatcher(stop)

    watcher._watch_windows()

    assert stop.requested


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows console branch of the key watcher",
)
def test_windows_key_watcher_uses_the_configured_stop_key(monkeypatch):
    """A non-escape stop key (e.g. Ctrl-D) must be watched instead of
    Escape — Escape then becomes ordinary discarded input."""

    import msvcrt

    presses = iter([stop_control.ESCAPE_KEY, "\x04"])

    monkeypatch.setattr(msvcrt, "kbhit", lambda: True)
    monkeypatch.setattr(msvcrt, "getwch", lambda: next(presses))

    stop = StopRequest()
    watcher = stop_control.KeyStopWatcher(stop, stop_key="ctrl-d")

    watcher._watch_windows()

    assert stop.requested


def test_resolve_stop_key_maps_friendly_names():
    assert stop_control._resolve_stop_key("escape") == stop_control.ESCAPE_KEY
    assert stop_control._resolve_stop_key("ESCAPE") == stop_control.ESCAPE_KEY
    assert stop_control._resolve_stop_key("ctrl-c") == "\x03"
    assert stop_control._resolve_stop_key("ctrl-d") == "\x04"


def test_resolve_stop_key_accepts_a_single_character():
    assert stop_control._resolve_stop_key("q") == "q"
    assert stop_control._resolve_stop_key(" ") == " "


def test_resolve_stop_key_rejects_multi_character_unknown_values():
    with pytest.raises(ValueError):
        stop_control._resolve_stop_key("backspace")