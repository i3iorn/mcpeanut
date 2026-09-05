from __future__ import annotations

import json
import urllib.error

import pytest

from mcpeanut.mcp_client.transport.http import HttpTransport


class FakeResponse:

    def __init__(self, body: bytes, headers: dict[str, str] | None = None):
        self._body = body
        self.headers = headers or {}

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class BrokenErrorBody:
    """An HTTPError file object whose .read() itself fails — the
    server dropped the connection right after sending the error
    status."""

    def read(self):
        raise OSError("connection reset by peer")

    def close(self):
        pass


def test_send_request_returns_the_parsed_json_body(monkeypatch):

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *a, **k: FakeResponse(json.dumps({"id": 1, "result": "ok"}).encode()),
    )

    transport = HttpTransport("http://example.test/mcp", {}, timeout=5.0)

    assert transport.send_request({"id": 1}) == {"id": 1, "result": "ok"}


def test_an_http_error_is_wrapped_in_a_runtime_error_with_the_body(monkeypatch):

    exc = urllib.error.HTTPError(
        "http://example.test/mcp", 500, "Internal Error", {}, io_body(b"boom")
    )

    def fake_urlopen(*a, **k):
        raise exc

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    transport = HttpTransport("http://example.test/mcp", {}, timeout=5.0)

    with pytest.raises(RuntimeError, match="HTTP 500.*boom"):
        transport.send_request({"id": 1})


def test_an_http_error_whose_body_cannot_be_read_still_raises_runtime_error(
    monkeypatch,
):
    """Regression lock: exc.read() is itself another network read —
    if the server drops the connection right after the error
    status, that raised a raw OSError instead of the RuntimeError
    every other failure path here produces."""

    exc = urllib.error.HTTPError(
        "http://example.test/mcp", 503, "Service Unavailable", {}, BrokenErrorBody()
    )

    def fake_urlopen(*a, **k):
        raise exc

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    transport = HttpTransport("http://example.test/mcp", {}, timeout=5.0)

    with pytest.raises(RuntimeError, match="HTTP 503"):
        transport.send_request({"id": 1})


def test_a_url_error_is_wrapped_in_a_runtime_error(monkeypatch):

    def fake_urlopen(*a, **k):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    transport = HttpTransport("http://example.test/mcp", {}, timeout=5.0)

    with pytest.raises(RuntimeError, match="Unable to reach MCP server"):
        transport.send_request({"id": 1})


def io_body(data: bytes):
    import io

    return io.BytesIO(data)
