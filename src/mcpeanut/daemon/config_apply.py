"""Apply a reloaded DaemonConfig to a running daemon, in place.

Kept separate from the daemon lifecycle/dispatch code: this module
knows how configuration maps onto live watcher/scheduler/alerter
state, the daemon object itself only hosts that state.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from mcpeanut.config.daemon_config import DaemonConfig

if TYPE_CHECKING:
    from mcpeanut.daemon.daemon import McPeanutDaemon


def _resolved(paths) -> list[str]:
    return [str(Path(p).resolve()) for p in paths]


def apply_config(daemon: McPeanutDaemon, cfg: DaemonConfig) -> dict:
    """Apply *cfg* to the running daemon where possible in place.

    Live-applied: watch_paths (diffed via add/remove_watch_path),
    poll_interval, validation_interval, ntfy_topic/server.
    Reported as restart_required: socket_path / db_path /
    versions_dir changes (already-bound/open resources) and an
    ``enabled: false`` (the daemon keeps running until stopped).
    """
    applied: list[str] = []
    restart_required: list[str] = []

    new_watch = _resolved(cfg.watch_paths)
    current = _resolved(daemon.watch_paths)
    for path in new_watch:
        if path not in current:
            daemon.add_watch_path(path)
            applied.append(f"watching+ {path}")
    for path in list(daemon.watch_paths):
        if str(Path(path).resolve()) not in new_watch:
            daemon.remove_watch_path(path)
            applied.append(f"watching- {path}")

    daemon.poll_interval = cfg.poll_interval
    if daemon._watcher is not None:
        daemon._watcher.poll_interval = cfg.poll_interval
    applied.append(f"poll_interval={cfg.poll_interval}")

    daemon.validation_interval = cfg.validation_interval
    if daemon._scheduler is not None:
        daemon._scheduler.interval = cfg.validation_interval
    applied.append(f"validation_interval={cfg.validation_interval}")

    daemon.ntfy_topic = cfg.ntfy_topic
    daemon.ntfy_server = cfg.ntfy_server
    if daemon._alerter is not None:
        daemon._alerter.ntfy_topic = cfg.ntfy_topic
        daemon._alerter.ntfy_server = cfg.ntfy_server.rstrip("/")
    applied.append("ntfy_topic/server updated")

    if cfg.socket_path and cfg.socket_path != daemon.socket_path:
        restart_required.append("socket_path")
    if cfg.db_path and cfg.db_path != daemon.db_path:
        restart_required.append("db_path")
    if cfg.versions_dir and cfg.versions_dir != daemon.versions_dir:
        restart_required.append("versions_dir")
    if not cfg.enabled:
        restart_required.append("enabled=false (daemon keeps running until stopped)")

    return {
        "applied": applied,
        "restart_required": restart_required,
        "watch_paths": list(daemon.watch_paths),
        "poll_interval": daemon.poll_interval,
        "validation_interval": daemon.validation_interval,
        "ntfy_topic": daemon.ntfy_topic,
        "ntfy_server": daemon.ntfy_server,
    }
