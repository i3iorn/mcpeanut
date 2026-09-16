from __future__ import annotations

import json
from typing import Any

import httpx

import mcpeanut
from mcpeanut.logging import get_logger

_logger = get_logger("mcp_client.transport.http")


class HttpTransport:
    """
    Talks to a remote MCP server over HTTP.

    This implements the request/response half of the MCP
    "Streamable HTTP" transport: every JSON-RPC message is
    POSTed to the server's endpoint and the reply is read back
    from the HTTP response body. A session id returned by the
    server (via the ``Mcp-Session-Id`` header, typically on the
    response to ``initialize``) is remembered and sent back on
    every subsequent request, as the spec requires.

    Server-initiated SSE streams (the other half of that
    transport, used for out-of-band server-to-client messages)
    are intentionally not implemented -- mcpeanut only needs
    synchronous request/response tool calls.

    Under the hood an ``httpx.Client`` is used, which maintains
    a connection pool so that repeated requests to the same
    server reuse the underlying TCP connection rather than
    performing a fresh handshake for every JSON-RPC call.
    """

    def __init__(
        self,
        url: str,
        headers: dict[str, str],
        timeout: float,
    ) -> None:

        self.url = url
        self.headers = dict(headers)
        self.timeout = timeout

        self._session_id: str | None = None
        self._client: httpx.Client | None = None

    def start(self) -> None:
        self._client = httpx.Client(
            timeout=httpx.Timeout(self.timeout),
        )

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def _post(
        self,
        message: dict[str, Any],
        *,
        expect_response: bool,
    ) -> dict[str, Any] | None:

        if self._client is None:
            raise RuntimeError(
                "HTTP transport not started."
            )

        body = json.dumps(message).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": f"MCPeanut v{mcpeanut.__version__}",
            **self.headers,
        }

        if self._session_id is not None:
            headers["Mcp-Session-Id"] = self._session_id

        method = message.get("method")

        _logger.debug(
            "Posting MCP message.",
            extra={
                "event": "http_transport_post",
                "url": self.url,
                "method": method,
                "message_id": message.get("id"),
                "expect_response": expect_response,
            },
        )

        try:
            response = self._client.post(
                self.url,
                content=body,
                headers=headers,
            )

            session_id = response.headers.get("Mcp-Session-Id")

            if session_id and session_id != self._session_id:
                _logger.debug(
                    "Adopted MCP session id.",
                    extra={
                        "event": "http_transport_session_id_set",
                        "url": self.url,
                    },
                )
                self._session_id = session_id

            if not expect_response:
                return None

            raw_body = response.text

        except httpx.HTTPStatusError as exc:

            raw_body = exc.response.text or str(exc.response.status_code)

            _logger.warning(
                "MCP server returned an HTTP error.",
                extra={
                    "event": "http_transport_http_error",
                    "url": self.url,
                    "method": method,
                    "status": exc.response.status_code,
                    "body": raw_body,
                },
            )

            raise RuntimeError(
                f"MCP server returned HTTP {exc.response.status_code}: "
                f"{raw_body}"
            ) from exc

        except httpx.HTTPError as exc:

            _logger.warning(
                "Unable to reach MCP server.",
                extra={
                    "event": "http_transport_unreachable",
                    "url": self.url,
                    "method": method,
                    "error": str(exc),
                },
            )

            raise RuntimeError(
                f"Unable to reach MCP server at {self.url}: "
                f"{exc}"
            ) from exc

        return self._parse_body(raw_body)

    @staticmethod
    def _parse_body(raw_body: str) -> dict[str, Any]:
        """
        Parse a response body that is either a plain JSON
        object, or a single Server-Sent Events frame carrying
        one ``data:`` JSON payload (both are valid under the MCP
        Streamable HTTP transport for a single request/response
        exchange).
        """

        stripped = raw_body.strip()

        if not stripped:
            raise RuntimeError(
                "MCP server returned an empty response."
            )

        if stripped.startswith("{"):

            try:
                return json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    "MCP server returned invalid JSON:\n"
                    + stripped
                ) from exc

        # Server-Sent Events framing: take the first "data:" line.
        for line in stripped.splitlines():

            line = line.strip()

            if not line.startswith("data:"):
                continue

            payload = line[len("data:"):].strip()

            try:
                return json.loads(payload)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    "MCP server returned invalid JSON in "
                    f"SSE payload:\n{payload}"
                ) from exc

        raise RuntimeError(
            "MCP server response did not contain a recognizable "
            f"JSON-RPC payload:\n{stripped}"
        )

    def send_notification(
        self,
        message: dict[str, Any],
    ) -> None:

        self._post(
            message,
            expect_response=False,
        )

    def send_request(
        self,
        message: dict[str, Any],
    ) -> dict[str, Any]:

        response = self._post(
            message,
            expect_response=True,
        )

        if response is None:
            raise RuntimeError(
                "MCP server did not return a response."
            )

        return response
