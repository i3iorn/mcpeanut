from __future__ import annotations

import json
import queue
import socket
import threading
import time
from typing import Any, Optional

from mcpeanut.logging import get_logger

_logger = get_logger(__name__)


class TCPTransport:
    """
    Minimal JSON-RPC transport over raw TCP.

    - Sends line-delimited JSON-RPC messages.
    - Receives line-delimited JSON-RPC responses.
    - Does NOT parse HTTP.
    - Assumes the server speaks the same framing.

    A single background reader thread continuously drains the
    socket and demultiplexes responses by JSON-RPC id into
    per-request queues, the same design StdioTransport uses and
    for the same reason: without it, two orchestration steps
    running in parallel and sharing one "tcp"-type server could
    interleave their writes on the socket, or have one thread
    read and discard the response another thread was waiting for.
    """

    def __init__(self, host: str, port: int, timeout: float = 10.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.sock: Optional[socket.socket] = None
        self.rfile = None
        self.wfile = None

        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[Any, queue.Queue] = {}

        self._reader_thread: threading.Thread | None = None
        self._reader_error: str | None = None

    # ------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------

    def start(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect((self.host, self.port))

        # The connect-time timeout above only bounds establishing
        # the connection. Once connected, the socket is switched to
        # blocking mode: the reader thread's readline() should block
        # until data (or disconnection) arrives, exactly like
        # StdioTransport's process.stdout.readline(). Per-request
        # timeouts are enforced separately, in send_request(), via
        # the response queue.
        sock.settimeout(None)

        # TCP_NODELAY: disable Nagle's algorithm so small JSON-RPC
        # payloads are sent immediately rather than buffered for up
        # to 40ms. SO_KEEPALIVE: detect dead connections within
        # minutes instead of the default 2+ hours.
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)

        # Buffered text-mode wrappers
        self.rfile = sock.makefile("r", encoding="utf-8", newline="\n")
        self.wfile = sock.makefile("w", encoding="utf-8", newline="\n")

        self.sock = sock

        self._reader_thread = threading.Thread(
            target=self._read_loop,
            name=f"mcp-tcp-reader-{self.host}:{self.port}",
            daemon=True,
        )
        self._reader_thread.start()

    def close(self) -> None:
        try:
            if self.wfile:
                self.wfile.close()
            if self.rfile:
                self.rfile.close()
            if self.sock:
                self.sock.close()
        finally:
            self.sock = None
            self.rfile = None
            self.wfile = None

            if self._reader_thread is not None:
                self._reader_thread.join(timeout=3)
                self._reader_thread = None

    # ------------------------------------------------------------
    # Background reader
    # ------------------------------------------------------------

    def _read_loop(self) -> None:
        """
        Runs on a dedicated thread for the connection's lifetime.

        Every line is parsed as one JSON-RPC message and routed to
        whichever send_request() call is waiting on that message's
        id. Unmatched or non-JSON-RPC lines are logged and dropped
        rather than raised, since a malformed line from the server
        shouldn't take down every in-flight request.
        """

        rfile = self.rfile

        if rfile is None:
            self._fail_all_pending("MCP TCP transport is not connected.")
            return

        try:

            while True:

                line = rfile.readline()

                if not line:
                    # The server may have dropped the connection
                    # transiently; attempt to reconnect with a
                    # short exponential backoff before giving up.
                    _logger.info(
                        "TCP connection dropped; attempting reconnect.",
                        extra={
                            "event": "tcp_reconnect_start",
                            "host": self.host,
                            "port": self.port,
                        },
                    )

                    for attempt in range(3):
                        try:
                            new_sock = socket.socket(
                                socket.AF_INET, socket.SOCK_STREAM
                            )
                            new_sock.settimeout(self.timeout)
                            new_sock.connect(
                                (self.host, self.port)
                            )
                            new_sock.settimeout(None)
                            new_sock.setsockopt(
                                socket.IPPROTO_TCP,
                                socket.TCP_NODELAY,
                                1,
                            )
                            new_sock.setsockopt(
                                socket.SOL_SOCKET,
                                socket.SO_KEEPALIVE,
                                1,
                            )

                            self.sock = new_sock
                            self.rfile = new_sock.makefile(
                                "r", encoding="utf-8", newline="\n"
                            )
                            self.wfile = new_sock.makefile(
                                "w", encoding="utf-8", newline="\n"
                            )

                            _logger.info(
                                "TCP reconnect succeeded.",
                                extra={
                                    "event": "tcp_reconnect_success",
                                    "host": self.host,
                                    "port": self.port,
                                },
                            )

                            # Restart the loop with the new rfile.
                            rfile = self.rfile
                            break
                        except OSError as reconnect_exc:
                            _logger.warning(
                                "TCP reconnect attempt %d failed.",
                                attempt + 1,
                                extra={
                                    "event": "tcp_reconnect_failed",
                                    "host": self.host,
                                    "port": self.port,
                                    "attempt": attempt + 1,
                                    "error": str(reconnect_exc),
                                },
                            )
                            time.sleep(1.0 * (attempt + 1))
                    else:
                        # All reconnect attempts exhausted.
                        self._fail_all_pending(
                            "MCP server closed the TCP connection "
                            "and reconnect failed."
                        )
                        return

                    # If reconnect succeeded, continue reading.
                    continue

                line = line.strip()

                if not line:
                    continue

                try:
                    response = json.loads(line)
                except json.JSONDecodeError:
                    _logger.warning(
                        "MCP TCP server returned invalid JSON, "
                        "discarding line: %.200r", line,
                    )
                    continue

                if not isinstance(response, dict) or "id" not in response:
                    # JSON-RPC notification; nothing to route it to.
                    continue

                self._dispatch(response["id"], response)

        except OSError as exc:
            self._fail_all_pending(f"MCP TCP connection failed: {exc}")

        except Exception:
            _logger.exception(
                "TCP reader thread for %s:%s crashed", self.host, self.port
            )
            self._fail_all_pending(
                "MCP TCP reader thread crashed unexpectedly."
            )

    def _dispatch(self, request_id: Any, response: dict[str, Any]) -> None:

        with self._pending_lock:
            target = self._pending.pop(request_id, None)

        if target is None:
            _logger.debug(
                "Dropping unmatched/late MCP TCP response for id=%s",
                request_id,
            )
            return

        target.put(("ok", response))

    def _fail_all_pending(self, message: str) -> None:

        self._reader_error = message

        with self._pending_lock:
            waiters = list(self._pending.values())
            self._pending.clear()

        for waiter in waiters:
            waiter.put(("error", message))

    # ------------------------------------------------------------
    # Sending
    # ------------------------------------------------------------

    def _send_line(self, obj: dict[str, Any]) -> None:
        if not self.wfile:
            raise RuntimeError("Transport not started")

        payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

        # Serialize writes: two concurrent tool calls (e.g. from
        # parallel orchestration steps sharing one TCP server) must
        # never interleave their JSON onto the same socket.
        with self._write_lock:
            self.wfile.write(payload + "\n")
            self.wfile.flush()

    def send_notification(self, message: dict[str, Any]) -> None:
        """
        JSON-RPC notifications have no response.
        """
        self._send_line(message)

    def send_request(self, message: dict[str, Any]) -> dict[str, Any]:
        """
        Send a JSON-RPC request and wait for its matching response.
        """
        if not self.rfile:
            raise RuntimeError("Transport not started")

        if self._reader_error is not None:
            raise RuntimeError(self._reader_error)

        request_id = message.get("id")

        response_queue: queue.Queue = queue.Queue(maxsize=1)

        with self._pending_lock:
            self._pending[request_id] = response_queue

        try:
            self._send_line(message)
        except Exception:
            with self._pending_lock:
                self._pending.pop(request_id, None)
            raise

        try:
            status, payload = response_queue.get(timeout=self.timeout)

        except queue.Empty:

            with self._pending_lock:
                self._pending.pop(request_id, None)

            raise RuntimeError(
                f"MCP server did not respond within {self.timeout:g}s "
                f"(request id: {request_id}). The call was abandoned; "
                "the server may still be processing it."
            )

        if status == "error":
            raise RuntimeError(payload)

        return payload
