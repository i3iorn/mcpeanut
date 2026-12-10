from __future__ import annotations

from dataclasses import dataclass, field

from .runtime import _DAEMON_SECTION, _require


@dataclass(frozen=True, slots=True)
class DaemonConfig:
    """
    Configuration for the background daemon (see mcpeanut.yaml's
    `daemon` section) — always active, not just in --orchestrate mode.

    These defaults are read at import time from mcpeanut.yaml; nothing
    is hardcoded in Python. CLI flags override them per-run where
    supported.
    """

    enabled: bool = _require(_DAEMON_SECTION, "enabled", "daemon")
    socket_path: str | None = _require(
        _DAEMON_SECTION, "socket_path", "daemon"
    )
    pid_file: str | None = _require(_DAEMON_SECTION, "pid_file", "daemon")
    db_path: str | None = _require(_DAEMON_SECTION, "db_path", "daemon")
    versions_dir: str | None = _require(
        _DAEMON_SECTION, "versions_dir", "daemon"
    )
    ntfy_topic: str | None = _require(_DAEMON_SECTION, "ntfy_topic", "daemon")
    ntfy_server: str = _require(_DAEMON_SECTION, "ntfy_server", "daemon")
    watch_paths: list[str] = field(
        default_factory=lambda: list(
            _require(_DAEMON_SECTION, "watch_paths", "daemon")
        )
    )
    poll_interval: float = float(
        _require(_DAEMON_SECTION, "poll_interval", "daemon")
    )
    validation_interval: float = float(
        _require(_DAEMON_SECTION, "validation_interval", "daemon")
    )

    def __post_init__(self) -> None:
        if self.poll_interval <= 0:
            raise ValueError("poll_interval must be greater than zero.")
        if self.validation_interval <= 0:
            raise ValueError("validation_interval must be greater than zero.")

    @classmethod
    def load(cls) -> "DaemonConfig":
        """Build from the *current* ``daemon:`` section values.

        Unlike the field defaults (frozen at import), this reads
        ``_DAEMON_SECTION`` at call time, so after
        ``mcpeanut.config.runtime.reload_config()`` it reflects the
        YAML as it stands on disk.
        """
        return cls(
            enabled=_require(_DAEMON_SECTION, "enabled", "daemon"),
            socket_path=_require(_DAEMON_SECTION, "socket_path", "daemon"),
            pid_file=_require(_DAEMON_SECTION, "pid_file", "daemon"),
            db_path=_require(_DAEMON_SECTION, "db_path", "daemon"),
            versions_dir=_require(_DAEMON_SECTION, "versions_dir", "daemon"),
            ntfy_topic=_require(_DAEMON_SECTION, "ntfy_topic", "daemon"),
            ntfy_server=_require(_DAEMON_SECTION, "ntfy_server", "daemon"),
            watch_paths=list(_require(_DAEMON_SECTION, "watch_paths", "daemon")),
            poll_interval=float(
                _require(_DAEMON_SECTION, "poll_interval", "daemon")
            ),
            validation_interval=float(
                _require(_DAEMON_SECTION, "validation_interval", "daemon")
            ),
        )

    def reload(self) -> "DaemonConfig":
        """Return a fresh config from disk (see :meth:`load`)."""
        return type(self).load()
