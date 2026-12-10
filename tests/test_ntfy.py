from __future__ import annotations

import json
import urllib.error

from mcpeanut.cli.interactive_shell.ntfy import (
    STOP_TOKEN,
    NtfyIO,
    NtfyStopWatcher,
)
from peanut_core.stop import StopRequest


class FakeStreamResponse:
    """Stands in for the context-managed object urlopen() returns
    when reading the ntfy JSON stream: iterating it yields raw
    lines, the same way http.client.HTTPResponse does."""

    def __init__(self, lines: list[bytes]):
        self._lines = lines

    def __enter__(self):
        return iter(self._lines)

    def __exit__(self, *exc_info):
        return False


def event_line(**fields) -> bytes:
    return (json.dumps(fields) + "\n").encode("utf-8")


def test_next_prompt_extracts_the_message_field(monkeypatch):

    lines = [
        event_line(event="open", topic="t"),
        event_line(event="keepalive", topic="t"),
        event_line(event="message", topic="t", message="hello there"),
    ]

    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **k: FakeStreamResponse(lines)
    )

    ntfy = NtfyIO("t")

    assert ntfy.next_prompt() == "hello there"


def test_next_prompt_ignores_blank_and_malformed_lines(monkeypatch):

    lines = [
        b"\n",
        b"not json at all\n",
        event_line(event="message", topic="t", message="   "),
        event_line(event="message", topic="t", message="real prompt"),
    ]

    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **k: FakeStreamResponse(lines)
    )

    ntfy = NtfyIO("t")

    assert ntfy.next_prompt() == "real prompt"


def test_next_prompt_reconnects_after_a_dropped_stream(monkeypatch):
    """The ntfy stream disconnecting (idle timeout, network blip) is
    normal and must not end the session — it should transparently
    reconnect and keep waiting for a message."""

    attempts = iter(
        [
            urllib.error.URLError("connection reset"),
            FakeStreamResponse(
                [event_line(event="message", topic="t", message="after retry")]
            ),
        ]
    )

    def fake_urlopen(*args, **kwargs):
        result = next(attempts)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)

    ntfy = NtfyIO("t")

    assert ntfy.next_prompt() == "after retry"


def test_publish_posts_the_text_to_the_topic_url(monkeypatch):

    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["data"] = request.data
        captured["headers"] = dict(request.header_items())
        return FakeStreamResponse([])

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    ntfy = NtfyIO("my-topic", server="https://ntfy.example.com")
    ntfy.publish("the answer", title="mcpeanut")

    assert captured["url"] == "https://ntfy.example.com/my-topic"
    assert captured["data"] == b"the answer"
    assert captured["headers"]["Title"] == "mcpeanut"


def test_publish_does_not_raise_on_a_network_failure(monkeypatch):
    """Best-effort by design: losing one push notification shouldn't
    crash the interactive session."""

    def fake_urlopen(*args, **kwargs):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    ntfy = NtfyIO("t")

    ntfy.publish("the answer")


# ======================================================================
# NtfyStopWatcher — remote "!stop" cancels the in-flight run
# ======================================================================


class FakeNtfySource:
    """A minimal NtfyIO stand-in feeding the watcher raw stream lines
    (no real network attachment)."""

    def __init__(self, lines: list[bytes]):
        self._lines = lines

    def _stream_lines(self):
        return iter(self._lines)

    @staticmethod
    def _extract_message(line: bytes) -> str | None:
        return NtfyIO._extract_message(line)


def test_ntfy_stop_watcher_requests_stop_on_the_stop_token():
    stop = StopRequest()

    watcher = NtfyStopWatcher(
        FakeNtfySource(
            [
                event_line(event="message", topic="t", message="a prompt"),
                event_line(event="message", topic="t", message=STOP_TOKEN),
                event_line(event="message", topic="t", message="after"),
            ]
        ),
        stop,
    )

    watcher.start()
    watcher._thread.join(timeout=5)

    assert stop.requested


def test_ntfy_stop_watcher_ignores_regular_messages():
    stop = StopRequest()

    watcher = NtfyStopWatcher(
        FakeNtfySource(
            [
                event_line(event="message", topic="t", message="a prompt"),
                event_line(event="message", topic="t", message="another prompt"),
            ]
        ),
        stop,
    )

    watcher.start()

    assert watcher._thread.join(timeout=5) is None

    assert not stop.requested
