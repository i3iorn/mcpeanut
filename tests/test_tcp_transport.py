from __future__ import annotations

import json
import socket
import threading
import time

import pytest

from mcpeanut.mcp_client.transport.tcp import TCPTransport


class FakeTcpServer:
    """A minimal TCP JSON-RPC server for exercising TCPTransport
    against real sockets and a real background reader thread —
    exactly the concurrency this transport needs to get right."""

    def __init__(self, handler):
        self._handler = handler
        self._server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_socket.bind(("127.0.0.1", 0))
        self._server_socket.listen(1)
        self.port = self._server_socket.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        conn, _ = self._server_socket.accept()
        try:
            self._handler(conn)
        except OSError:
            pass
        finally:
            conn.close()

    def close(self) -> None:
        self._server_socket.close()


def test_concurrent_requests_are_not_misrouted_to_each_other():
    """The bug this locks in: a naive readline() loop with no
    demultiplexing (the transport's state before this fix) could
    hand one thread's response to a different thread's
    send_request() call. Replying out of request order (the
    second request answered first) is what would expose that."""

    def handler(conn):
        rfile = conn.makefile("r", encoding="utf-8", newline="\n")
        wfile = conn.makefile("w", encoding="utf-8", newline="\n")

        first = json.loads(rfile.readline())
        second = json.loads(rfile.readline())

        # Reply out of order: second request's response first.
        wfile.write(
            json.dumps({"id": second["id"], "result": "second-result"}) + "\n"
        )
        wfile.flush()
        time.sleep(0.05)
        wfile.write(
            json.dumps({"id": first["id"], "result": "first-result"}) + "\n"
        )
        wfile.flush()

    server = FakeTcpServer(handler)
    transport = TCPTransport("127.0.0.1", server.port, timeout=5.0)
    transport.start()

    try:
        results = {}

        def call(request_id, delay):
            time.sleep(delay)
            response = transport.send_request(
                {"jsonrpc": "2.0", "id": request_id, "method": "noop"}
            )
            results[request_id] = response["result"]

        t1 = threading.Thread(target=call, args=("req-1", 0))
        t2 = threading.Thread(target=call, args=("req-2", 0.01))
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        assert results == {
            "req-1": "first-result",
            "req-2": "second-result",
        }
    finally:
        transport.close()
        server.close()


def test_send_request_times_out_with_a_runtime_error():
    """Matches StdioTransport's contract: a stalled response raises
    a RuntimeError naming the timeout, not a raw socket/queue
    exception the caller has to know to expect."""

    def handler(conn):
        # Read the request but never reply.
        rfile = conn.makefile("r", encoding="utf-8", newline="\n")
        rfile.readline()
        time.sleep(1)

    server = FakeTcpServer(handler)
    transport = TCPTransport("127.0.0.1", server.port, timeout=0.2)
    transport.start()

    try:
        with pytest.raises(RuntimeError, match="did not respond within"):
            transport.send_request({"jsonrpc": "2.0", "id": "1", "method": "noop"})
    finally:
        transport.close()
        server.close()


def test_a_dropped_connection_fails_the_pending_request():

    def handler(conn):
        rfile = conn.makefile("r", encoding="utf-8", newline="\n")
        rfile.readline()
        # Close without responding.

    server = FakeTcpServer(handler)
    transport = TCPTransport("127.0.0.1", server.port, timeout=5.0)
    transport.start()

    try:
        with pytest.raises(RuntimeError, match="closed the TCP connection"):
            transport.send_request({"jsonrpc": "2.0", "id": "1", "method": "noop"})
    finally:
        transport.close()
        server.close()
