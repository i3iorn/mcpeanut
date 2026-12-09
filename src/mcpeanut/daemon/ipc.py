"""IPC transport for the mcpeanut background daemon.

Uses Unix domain sockets on POSIX and TCP localhost on Windows.  The
daemon listens on a well-known socket path; the CLI client connects,
sends a :class:`DaemonRequest`, and reads a :class:`DaemonResponse`.
"""

from __future__ import annotations

import os
import socket
import socketserver
import sys
from typing import Callable, Optional

from mcpeanut.daemon.protocol import DaemonRequest, DaemonResponse, ProtocolError


# ---------------------------------------------------------------------------
# Socket path
# ---------------------------------------------------------------------------


def default_socket_path() -> str:
    """Return the default IPC socket path for this platform."""
    if sys.platform == "win32":
        # Windows: use a TCP port file in the temp directory.
        return os.path.join(
            os.environ.get("TEMP", r"C:\Windows\Temp"),
            "mcpeanut_daemon.port",
        )
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR") or tempfile_gettempdir()
    return os.path.join(runtime_dir, "mcpeanut_daemon.sock")


def tempfile_gettempdir() -> str:
    import tempfile

    return tempfile.gettempdir()


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------


class DaemonRequestHandler(socketserver.BaseRequestHandler):
    """Handle one IPC connection: read a request, dispatch, write a response."""

    def handle(self) -> None:
        # Read the request line (JSON, newline-terminated).
        buffer = b""
        while True:
            chunk = self.request.recv(4096)
            if not chunk:
                break
            buffer += chunk
            if b"\n" in buffer:
                break

        if not buffer:
            return

        text = buffer.decode("utf-8").strip()
        try:
            request = DaemonRequest.from_json(text)
            if request.protocol_version != 1:
                raise ProtocolError(
                    f"unsupported protocol version {request.protocol_version}"
                )
            response = self.server.dispatch(request)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            response = DaemonResponse(ok=False, error=str(exc))

        payload = response.to_json().encode("utf-8") + b"\n"
        try:
            self.request.sendall(payload)
        except (OSError, BrokenPipeError):
            pass


# ---------------------------------------------------------------------------
# IPC server
# ---------------------------------------------------------------------------


class _DaemonIPCServerBase(socketserver.ThreadingMixIn):
    """Base with threading; address_family set by platform subclass."""
    daemon_threads = True
    allow_reuse_address = True

    def dispatch(self, request: DaemonRequest) -> DaemonResponse:
        return self._dispatch(request)


if sys.platform == "win32":

    class DaemonIPCServer(_DaemonIPCServerBase, socketserver.TCPServer):
        """Windows IPC server over TCP localhost."""

        def __init__(
            self,
            socket_path: str,
            dispatch: Callable[[DaemonRequest], DaemonResponse],
        ):
            self._dispatch = dispatch
            self._socket_path = socket_path
            _host, port_str = _read_port_file(socket_path)
            if port_str is None:
                port = 0
            else:
                port = int(port_str)
            socketserver.TCPServer.__init__(
                self, ("127.0.0.1", port), DaemonRequestHandler
            )
            _write_port_file(socket_path, self.server_address[1])

        def server_close(self) -> None:
            super().server_close()

else:

    class DaemonIPCServer(_DaemonIPCServerBase, socketserver.UnixStreamServer):
        """POSIX IPC server over Unix domain socket."""

        def __init__(
            self,
            socket_path: str,
            dispatch: Callable[[DaemonRequest], DaemonResponse],
        ):
            self._dispatch = dispatch
            self._socket_path = socket_path
            if os.path.exists(socket_path):
                os.unlink(socket_path)
            socketserver.UnixStreamServer.__init__(
                self, socket_path, DaemonRequestHandler
            )

        def server_close(self) -> None:
            super().server_close()
            if os.path.exists(self._socket_path):
                try:
                    os.unlink(self._socket_path)
                except OSError:
                    pass


def _read_port_file(path: str) -> tuple[Optional[str], Optional[str]]:
    try:
        with open(path, "r") as f:
            content = f.read().strip()
            if content:
                return ("127.0.0.1", content)
    except OSError:
        pass
    return (None, None)


def _write_port_file(path: str, port: int) -> None:
    with open(path, "w") as f:
        f.write(str(port))


# ---------------------------------------------------------------------------
# IPC client
# ---------------------------------------------------------------------------


def send_request(
    request: DaemonRequest,
    socket_path: str,
    *,
    timeout: float = 30.0,
) -> DaemonResponse:
    """Send a request to the daemon and return the response."""
    if sys.platform == "win32":
        _host, port_str = _read_port_file(socket_path)
        if port_str is None:
            return DaemonResponse(
                ok=False, error="daemon not running (no port file)"
            )
        addr = ("127.0.0.1", int(port_str))
    else:
        addr = socket_path

    with socket.socket(
        socket.AF_UNIX if sys.platform != "win32" else socket.AF_INET,
        socket.SOCK_STREAM,
    ) as sock:
        sock.settimeout(timeout)
        try:
            sock.connect(addr)
        except (OSError, ConnectionRefusedError, FileNotFoundError):
            return DaemonResponse(ok=False, error="daemon not running")

        payload = request.to_json().encode("utf-8") + b"\n"
        sock.sendall(payload)

        buffer = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buffer += chunk
            if b"\n" in buffer:
                break

        if not buffer:
            return DaemonResponse(ok=False, error="empty response from daemon")

        return DaemonResponse.from_json(buffer.decode("utf-8").strip())


def daemon_is_running(socket_path: str) -> bool:
    """Return True if the daemon is accepting connections on the socket."""
    request = DaemonRequest(cmd="ping")
    response = send_request(request, socket_path, timeout=2.0)
    return response.ok
