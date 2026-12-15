"""daemon.services.build_services factory (extracted from _open_services)."""

from __future__ import annotations

from mcpeanut.coding import CodingEngine, NullPatchHandler, TaskStateStore
from mcpeanut.daemon.alerts import DisturbanceAlerter
from mcpeanut.daemon.disturbance import DisturbanceService
from mcpeanut.daemon.patch_handler import McPeanutPatchHandler
from mcpeanut.daemon.services import DaemonServices, build_services
from mcpeanut.validation import AccuracySuite
from mcpeanut.versioning import VersionStore


def _build(tmp_path, monkeypatch, **overrides):
    # Isolate from the developer's persisted servers-file user setting.
    monkeypatch.setattr(
        "mcpeanut.daemon.services.get_user_setting", lambda _key: None
    )
    kwargs = {
        "db_path": str(tmp_path / "coding.db"),
        "versions_dir": str(tmp_path / ".versions"),
        "workspace": str(tmp_path),
    }
    kwargs.update(overrides)
    return build_services(**kwargs)


def test_build_services_without_servers_has_builtin_tools_and_is_plan_only(
    tmp_path, monkeypatch
):
    services = _build(tmp_path, monkeypatch)
    try:
        assert isinstance(services, DaemonServices)
        assert isinstance(services.task_store, TaskStateStore)
        assert isinstance(services.version_store, VersionStore)
        assert isinstance(services.accuracy_suite, AccuracySuite)
        assert isinstance(services.engine, CodingEngine)
        assert isinstance(services.alerter, DisturbanceAlerter)
        assert isinstance(services.disturbance, DisturbanceService)
        # No external MCP servers configured, but built-in local tools
        # are always available on the manager.
        assert services.mcp is not None
        names = {
            tool["name"] for tool in services.mcp.list_tools()
        }
        assert "workspace.read_file" in names
        assert "workspace.write_file" in names
        assert "system_info.info" in names
        # Without provider/model, the daemon stays in plan-only mode.
        assert isinstance(services.engine.patch_handler, NullPatchHandler)
        # Worker pool is live.
        assert services.executor.submit(lambda: 42).result(timeout=10) == 42
    finally:
        services.executor.shutdown(wait=True)
        services.task_store.close()


def test_build_services_provider_with_builtin_tools_builds_agent_handler(
    tmp_path, monkeypatch
):
    services = _build(
        tmp_path, monkeypatch, provider="ollama", model="some-model"
    )
    try:
        assert services.mcp is not None
        assert isinstance(
            services.engine.patch_handler, McPeanutPatchHandler
        )
    finally:
        services.executor.shutdown(wait=True)
        services.task_store.close()
