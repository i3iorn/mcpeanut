"""Phase F: config reload (runtime.reload_config + daemon apply_config)."""

from __future__ import annotations

import copy

import pytest

from mcpeanut.config import _loader, runtime
from mcpeanut.config.daemon_config import DaemonConfig
from mcpeanut.daemon.protocol import DaemonRequest


@pytest.fixture
def mutated_yaml(monkeypatch):
    """Patch the loader to return a mutated copy; always restore real values."""
    real_load = _loader.load_raw_config
    mutated = real_load()
    mutated["daemon"]["poll_interval"] = 9.5
    mutated["daemon"]["validation_interval"] = 42.0
    mutated["daemon"]["ntfy_topic"] = "reloaded-topic"
    mutated["daemon"]["watch_paths"] = ["/tmp/peanut-reload-watch"]
    monkeypatch.setattr(_loader, "load_raw_config", lambda: copy.deepcopy(mutated))
    yield mutated
    # Restore import-time values from the real file.
    monkeypatch.setattr(_loader, "load_raw_config", real_load)
    runtime.reload_config()


def test_reload_config_updates_sections_in_place(mutated_yaml):
    section_before = runtime._DAEMON_SECTION
    assert section_before["poll_interval"] != 9.5

    runtime.reload_config()

    # Same dict object (importers holding a reference see fresh values).
    assert runtime._DAEMON_SECTION is section_before
    assert section_before["poll_interval"] == 9.5

    cfg = DaemonConfig.load()
    assert cfg.poll_interval == 9.5
    assert cfg.validation_interval == 42.0
    assert cfg.ntfy_topic == "reloaded-topic"


def test_daemon_apply_config_live_changes(tmp_path):
    from mcpeanut.daemon.daemon import McPeanutDaemon
    from mcpeanut.daemon.scheduler import TaskScheduler

    watch_a = tmp_path / "a"
    watch_a.mkdir()
    daemon = McPeanutDaemon(
        workspace=str(tmp_path),
        db_path=str(tmp_path / "coding.db"),
        versions_dir=str(tmp_path / ".versions"),
        watch_paths=[str(watch_a)],
        poll_interval=5.0,
        validation_interval=300.0,
    )
    daemon._open_services()
    from mcpeanut.daemon.watcher import FileWatcher

    daemon._watcher = FileWatcher(
        paths=[str(watch_a)], on_change=lambda _p: None, poll_interval=5.0
    )
    daemon._scheduler = TaskScheduler(
        callback=lambda: None, interval=300.0
    )
    try:
        summary = daemon.apply_config(
            DaemonConfig(
                enabled=True,
                socket_path="/some/other.sock",
                pid_file=None,
                db_path=None,
                versions_dir=None,
                ntfy_topic="topic-x",
                ntfy_server="https://example.com/",
                watch_paths=[],
                poll_interval=9.0,
                validation_interval=42.0,
            )
        )
        assert daemon.watch_paths == []
        assert daemon.poll_interval == 9.0
        assert daemon._watcher.poll_interval == 9.0
        assert daemon.validation_interval == 42.0
        assert daemon._scheduler.interval == 42.0
        assert daemon._alerter.ntfy_topic == "topic-x"
        assert daemon._alerter.ntfy_server == "https://example.com"
        assert summary["restart_required"] == ["socket_path"]
    finally:
        daemon.stop()


def test_handle_reload_applies_yaml_changes(tmp_path, mutated_yaml):
    from mcpeanut.daemon.daemon import McPeanutDaemon

    daemon = McPeanutDaemon(
        workspace=str(tmp_path),
        db_path=str(tmp_path / "coding.db"),
        versions_dir=str(tmp_path / ".versions"),
        poll_interval=5.0,
        validation_interval=300.0,
    )
    daemon._open_services()
    try:
        result = daemon._handle_reload(DaemonRequest(cmd="reload"))
        assert result["status"] == "reloaded"
        assert result["poll_interval"] == 9.5
        assert result["validation_interval"] == 42.0
        assert result["ntfy_topic"] == "reloaded-topic"
        assert daemon.poll_interval == 9.5
    finally:
        daemon.stop()
