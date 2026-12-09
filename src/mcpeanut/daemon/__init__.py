"""mcpeanut background daemon package.

Provides ``McPeanutDaemon``, ``run_daemon``, and IPC helpers for
running mcpeanut as a persistent background agent (Jarvis-style).
"""

from .alerts import DEFAULT_NTFY_SERVER, DisturbanceAlerter
from .daemon import DEFAULT_PID_FILE, McPeanutDaemon, is_daemon_running, run_daemon
from .ipc import DaemonIPCServer, default_socket_path, daemon_is_running, send_request
from .protocol import PROTOCOL_VERSION, DaemonRequest, DaemonResponse, ProtocolError
from .scheduler import TaskScheduler
from .watcher import FileWatcher

__all__ = [
    "DEFAULT_PID_FILE",
    "McPeanutDaemon",
    "is_daemon_running",
    "run_daemon",
    "DisturbanceAlerter",
    "DEFAULT_NTFY_SERVER",
    "FileWatcher",
    "TaskScheduler",
    "DaemonIPCServer",
    "default_socket_path",
    "daemon_is_running",
    "send_request",
    "PROTOCOL_VERSION",
    "DaemonRequest",
    "DaemonResponse",
    "ProtocolError",
]
