from __future__ import annotations

import json
import socket
from typing import Any, Optional


class TCPTransport:
    """
    Minimal JSON-RPC transport over raw TCP.

    - Sends line-delimited JSON-RPC messages.
    - Receives line-delimited JSON-RPC responses.
    - Does NOT parse HTTP.
    - Assumes the server speaks the same framing.
    """

    def __init__(self, host: str, port: int, timeout: float = 10.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.sock: Optional[socket.socket] = None
        self.rfile = None
        self.wfile = None

    # ------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------

    def start(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect((self.host, self.port))

        # Buffered text-mode wrappers
        self.rfile = sock.makefile("r", encoding="utf-8", newline="\n")
        self.wfile = sock.makefile("w", encoding="utf-8", newline="\n")

        self.sock = sock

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

    # ------------------------------------------------------------
    # Sending
    # ------------------------------------------------------------

    def _send_line(self, obj: dict[str, Any]) -> None:
        if not self.wfile:
            raise RuntimeError("Transport not started")

        payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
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

        request_id = message.get("id")
        self._send_line(message)

        # Read until we find a response with matching id
        while True:
            line = self.rfile.readline()
            if not line:
                raise ConnectionError("Server closed connection")

            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except Exception:
                # Ignore garbage; server should not send HTTP or non-JSON
                continue

            # Must match the request ID
            if obj.get("id") == request_id:
                return obj
