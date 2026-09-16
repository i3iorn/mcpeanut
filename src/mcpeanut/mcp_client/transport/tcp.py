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
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(self.timeout)
            sock.connect((self.host, self.port))

            sock.settimeout(None)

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
        except Exception:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
            raise

    def close(self) -> None:
        _logger.info(
            "TCPTransport.close() started",
            extra={"event": "tcp_transport_close_start", "host": self.host, "port": self.port},
        )
        _logger.trace(
            "TCPTransport.close() TRACE: wfile=%s rfile=%s sock=%s reader=%s",
            bool(self.wfile), bool(self.rfile), bool(self.sock), self._reader_thread is not None,
            extra={"event": "tcp_transport_close_trace_pre"},
        )
        try:
            _logger.trace("TCPTransport.close() TRACE: about to close wfile", extra={"event": "tcp_transport_close_trace_wfile"})
            _logger.trace("TCPTransport.close() TRACE: about to close sock FIRST", extra={"event": "tcp_transport_close_trace_sock_first"})
            if self.sock:
                _logger.trace("TCPTransport.close() TRACE: closing sock fd=%s", extra={"event": "tcp_transport_close_trace_closing_sock", "sock": self.sock})
                self.sock.close()
                _logger.trace("TCPTransport.close() TRACE: sock closed", extra={"event": "tcp_transport_close_trace_sock_done"})
            # Skip rfile.close() — it hangs blocking on the buffered wrapper.
            # The socket close above breaks the connection; the OS cleans up descriptors.
            _logger.trace("TCPTransport.close() TRACE: skipping rfile.close() to avoid hang", extra={"event": "tcp_transport_close_trace_skip_rfile"})
            if self.wfile:
                try:
                    self.wfile.close()
                except Exception:
                    pass
        finally:
            _logger.trace("TCPTransport.close() TRACE: finally block before null refs", extra={"event": "tcp_transport_close_trace_finally_pre"})
            _logger.info("TCPTransport.close() nulling refs", extra={"event": "tcp_transport_close_null_refs"})
            self.sock = None
            self.rfile = None
            self.wfile = None
            _logger.trace("TCPTransport.close() TRACE: refs nulled", extra={"event": "tcp_transport_close_trace_refs_nulled"})

            if self._reader_thread is not None:
                _logger.info("TCPTransport.close() joining reader thread", extra={"event": "tcp_transport_close_join"})
                _logger.trace("TCPTransport.close() TRACE: joining reader thread name=%s alive=%s", self._reader_thread.name, self._reader_thread.is_alive(), extra={"event": "tcp_transport_close_trace_join_pre"})
                self._reader_thread.join(timeout=0.5)
                _logger.trace("TCPTransport.close() TRACE: reader thread joined", extra={"event": "tcp_transport_close_trace_join_post"})
                self._reader_thread = None
                _logger.info("TCPTransport.close() done", extra={"event": "tcp_transport_close_done"})
            else:
                _logger.info("TCPTransport.close() done (no reader thread)", extra={"event": "tcp_transport_close_done"})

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
                    # Reconnect logic disabled for stability; the
                    # TCP_NODELAY + SO_KEEPALIVE socket options
                    # (added above) already reduce dead-connection
                    # detection time significantly.
                    self._fail_all_pending(
                        "MCP server closed the TCP connection."
                    )
                    return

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
        if request_id is None:
            import uuid
            request_id = str(uuid.uuid4())
            message = {**message, "id": request_id}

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
