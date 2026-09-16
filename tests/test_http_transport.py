from __future__ import annotations

import json

import httpx
import pytest

from mcpeanut.mcp_client.transport.http import HttpTransport


def test_send_request_returns_the_parsed_json_body(monkeypatch):

    resp = httpx.Response(
        200,
        json={"id": 1, "result": "ok"},
    )

    monkeypatch.setattr(
        "httpx.Client.post",
        lambda self, *a, **k: resp,
    )

    transport = HttpTransport("http://example.test/mcp", {}, timeout=5.0)
    transport.start()

    assert transport.send_request({"id": 1}) == {"id": 1, "result": "ok"}


def test_an_http_error_is_wrapped_in_a_runtime_error_with_the_body(monkeypatch):

    resp = httpx.Response(
        500,
        text="boom",
    )

    def fake_post(self, *a, **k):
        raise httpx.HTTPStatusError(
            "Server Error",
            request=httpx.Request("POST", "http://example.test/mcp"),
            response=resp,
        )

    monkeypatch.setattr("httpx.Client.post", fake_post)

    transport = HttpTransport("http://example.test/mcp", {}, timeout=5.0)
    transport.start()

    with pytest.raises(RuntimeError, match="HTTP 500.*boom"):
        transport.send_request({"id": 1})


def test_an_http_error_whose_body_cannot_be_read_still_raises_runtime_error(
    monkeypatch,
):
    """Regression lock: if the server drops the connection right
    after the error status, the RuntimeError must still surface
    cleanly rather than raising a raw exception."""

    resp = httpx.Response(503, text="")

    def fake_post(self, *a, **k):
        raise httpx.HTTPStatusError(
            "Service Unavailable",
            request=httpx.Request("POST", "http://example.test/mcp"),
            response=resp,
        )

    monkeypatch.setattr("httpx.Client.post", fake_post)

    transport = HttpTransport("http://example.test/mcp", {}, timeout=5.0)
    transport.start()

    with pytest.raises(RuntimeError, match="HTTP 503"):
        transport.send_request({"id": 1})


def test_a_url_error_is_wrapped_in_a_runtime_error(monkeypatch):

    def fake_post(self, *a, **k):
        raise httpx.ConnectError("no route to host")

    monkeypatch.setattr("httpx.Client.post", fake_post)

    transport = HttpTransport("http://example.test/mcp", {}, timeout=5.0)
    transport.start()

    with pytest.raises(RuntimeError, match="Unable to reach MCP server"):
        transport.send_request({"id": 1})
