from __future__ import annotations

import json
import urllib.error

import pytest

from mcpeanut.cli.interactive_shell.ntfy import NtfyIO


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
