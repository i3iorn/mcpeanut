"""Daemon service wiring: build the daemon's singletons in one place.

Extracted from ``McPeanutDaemon._open_services`` so construction is
a pure factory (config in, :class:`DaemonServices` out) that tests
can call without signals, sockets, or a running daemon. The daemon
class keeps only lifecycle + IPC dispatch.

When an LLM provider is available, the engine is wired with
``McPeanutPatchHandler`` for real agent-driven file edits; built-in
workspace tools exist even without external MCP servers. Without a
configured provider/model it falls back to ``NullPatchHandler``
(plan-only mode).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

from peanut_logging import get_logger
from peanut_mcp import MCPServerManager
from peanut_providers import ProviderError
from peanut_tools import ToolExecutor, ToolRegistry

from mcpeanut.agent import AgentConfig
from mcpeanut.builtin_tools import register_builtin_tools
from mcpeanut.internal_tools import (
    InternalState,
    register_system_info_tools,
)
from mcpeanut.coding import CodingEngine, NullPatchHandler, TaskStateStore
from mcpeanut.config import MAX_TOOL_RESULT_CHARS, get_user_setting, load_server_configs
from mcpeanut.daemon.alerts import DEFAULT_NTFY_SERVER, DisturbanceAlerter
from mcpeanut.daemon.disturbance import DisturbanceService
from mcpeanut.daemon.patch_handler import build_patch_handler
from mcpeanut.validation import AccuracySuite
from mcpeanut.versioning import VersionStore

_logger = get_logger("daemon.services")


@dataclass
class DaemonServices:
    """Everything ``McPeanutDaemon`` owns after ``_open_services``."""

    task_store: TaskStateStore
    version_store: VersionStore
    accuracy_suite: AccuracySuite
    engine: CodingEngine
    executor: ThreadPoolExecutor
    alerter: DisturbanceAlerter
    disturbance: DisturbanceService
    mcp: Optional[MCPServerManager] = None


def _resolve_server_configs(
    *,
    servers_file: Optional[str],
    server: Optional[str],
    server_args: list[str],
    workspace: str,
    remote_servers: Optional[list[str]],
) -> list:
    server_configs: list = []
    if servers_file:
        server_configs.extend(load_server_configs(servers_file))
    elif server:
        from peanut_mcp import StdioServerConfig

        server_configs.append(
            StdioServerConfig(
                name="local",
                command=server,
                args=server_args,
                cwd=workspace,
            )
        )
    else:
        persisted = get_user_setting("servers-file")
        if persisted:
            try:
                server_configs.extend(load_server_configs(persisted))
            except ValueError:
                pass
    for entry in remote_servers or []:
        name, separator, url = entry.partition("=")
        if separator and name.strip() and url.strip():
            from peanut_mcp import RemoteServerConfig

            server_configs.append(
                RemoteServerConfig(name=name.strip(), url=url.strip())
            )
    return server_configs


def build_services(
    *,
    db_path: str,
    versions_dir: str,
    workspace: str,
    servers_file: Optional[str] = None,
    server: Optional[str] = None,
    server_args: Optional[list[str]] = None,
    remote_servers: Optional[list[str]] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_workers: int = 2,
    ntfy_topic: Optional[str] = None,
    ntfy_server: str = DEFAULT_NTFY_SERVER,
) -> DaemonServices:
    """Build all daemon singletons from explicit configuration."""
    task_store = TaskStateStore(db_path)
    version_store = VersionStore(versions_dir)
    accuracy_suite = AccuracySuite(
        enable_regression=True,
        enable_consistency=True,
    )

    # MCP servers + built-in tools + tool registry + tool executor.
    # Built-in workspace/system_info tools are always registered, so
    # the daemon still has a usable executor when no external server
    # (and no servers-file) is configured.
    mcp: Optional[MCPServerManager] = MCPServerManager()
    server_configs = _resolve_server_configs(
        servers_file=servers_file,
        server=server,
        server_args=list(server_args or []),
        workspace=workspace,
        remote_servers=remote_servers,
    )
    if server_configs:
        mcp.load_servers(server_configs)
    register_builtin_tools(mcp, root=workspace)
    internal_state = InternalState(
        provider=provider or "",
        model=model or "",
        servers_file=servers_file,
        base_url=base_url,
    )
    register_system_info_tools(mcp, internal_state)
    mcp.start()
    tools = ToolRegistry.from_mcp(mcp.list_tools())
    tool_executor = ToolExecutor(
        mcp=mcp,
        registry=tools,
        max_result_chars=MAX_TOOL_RESULT_CHARS,
    )

    # LLM provider + patch handler (plan-only fallback)
    patch_handler = NullPatchHandler()
    if provider and model and tool_executor is not None:
        try:
            patch_handler = build_patch_handler(
                provider_name=provider,
                model=model,
                executor=tool_executor,
                version_store=version_store,
                agent_config=AgentConfig(),
                base_url=base_url,
            )
            _logger.info(
                "agent patch handler active",
                extra={
                    "event": "daemon_agent_handler",
                    "provider": provider,
                    "model": model,
                },
            )
        except ProviderError as exc:
            _logger.warning(
                "could not build agent patch handler, falling back "
                "to NullPatchHandler",
                extra={
                    "event": "daemon_agent_handler_fallback",
                    "error": str(exc),
                },
            )

    engine = CodingEngine(
        state_store=task_store,
        patch_handler=patch_handler,
        store=version_store,
        accuracy_suite=accuracy_suite,
    )
    executor = ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="mcpeanut-task",
    )
    alerter = DisturbanceAlerter(
        ntfy_topic=ntfy_topic,
        ntfy_server=ntfy_server,
    )
    disturbance = DisturbanceService(
        task_store=task_store,
        version_store=version_store,
        alerter=alerter,
    )
    return DaemonServices(
        task_store=task_store,
        version_store=version_store,
        accuracy_suite=accuracy_suite,
        engine=engine,
        executor=executor,
        alerter=alerter,
        disturbance=disturbance,
        mcp=mcp,
    )
