"""IPC protocol between the mcpeanut CLI client and the background daemon.

Messages are JSON objects sent over a socket.  Every request carries a
``cmd`` field naming the operation and an optional ``task_id`` or
``workspace`` for scoping.  Every response carries ``ok`` (bool), an
optional ``result`` payload, and an optional ``error`` string.

The protocol is versioned so a client can refuse to talk to a daemon
with an incompatible schema.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

PROTOCOL_VERSION = 1


@dataclass(slots=True)
class DaemonRequest:
    """A request from the CLI client to the daemon."""

    cmd: str
    args: dict[str, Any] = field(default_factory=dict)
    task_id: Optional[str] = None
    workspace: Optional[str] = None
    protocol_version: int = PROTOCOL_VERSION

    def to_json(self) -> str:
        return json.dumps(
            {
                "cmd": self.cmd,
                "args": self.args,
                "task_id": self.task_id,
                "workspace": self.workspace,
                "protocol_version": self.protocol_version,
            }
        )

    @classmethod
    def from_json(cls, text: str) -> "DaemonRequest":
        payload = json.loads(text)
        return cls(
            cmd=payload["cmd"],
            args=payload.get("args", {}),
            task_id=payload.get("task_id"),
            workspace=payload.get("workspace"),
            protocol_version=payload.get("protocol_version", PROTOCOL_VERSION),
        )


@dataclass(slots=True)
class DaemonResponse:
    """A response from the daemon to the CLI client."""

    ok: bool
    result: Optional[Any] = None
    error: Optional[str] = None
    protocol_version: int = PROTOCOL_VERSION

    def to_json(self) -> str:
        return json.dumps(
            {
                "ok": self.ok,
                "result": self.result,
                "error": self.error,
                "protocol_version": self.protocol_version,
            }
        )

    @classmethod
    def from_json(cls, text: str) -> "DaemonResponse":
        payload = json.loads(text)
        return cls(
            ok=payload["ok"],
            result=payload.get("result"),
            error=payload.get("error"),
            protocol_version=payload.get("protocol_version", PROTOCOL_VERSION),
        )


class ProtocolError(Exception):
    """Raised when a request or response uses an incompatible protocol version."""
