from __future__ import annotations

import argparse

from ..config import (
    LoggingConfig,
    RemoteServerConfig,
    ServerConfig,
    StdioServerConfig,
    get_user_setting,
    load_server_configs,
)
from mcpeanut.logging import get_logger
from ..orchestration import OrchestrationConfig

_logger = get_logger("cli")
# Resolved server file tracked for /reload support. Only written
# by _build_server_configs; read by interactive commands.
_RESOLVED_SERVER_FILE: str | None = None


def get_resolved_server_file() -> str | None:
    return _RESOLVED_SERVER_FILE


def _build_logging_config(args) -> LoggingConfig:
    """Resolve app-wide LoggingConfig from CLI args."""

    return LoggingConfig(
        log_file=args.log_file or None,
        log_format=args.log_format,
        log_level=args.log_level,
    )


def _build_server_configs(
    args,
    parser: argparse.ArgumentParser,
) -> list[ServerConfig]:
    """
    Resolve the list of MCP servers to connect to from CLI args.

    mcpeanut has no built-in default server: at least one of
    --servers-file, --server, or --remote must be given.
    --servers-file takes priority over --server/--server-arg/
    --cwd; --remote can be layered on top of either.

    If NONE of those are given at all, fall back to the
    persisted `servers-file` user setting (see
    `mcpeanut config set servers-file <path>`), if one is set.
    """

    configs: list[ServerConfig] = []
    global _RESOLVED_SERVER_FILE

    if args.servers_file:

        try:
            configs.extend(
                load_server_configs(args.servers_file)
            )
            _RESOLVED_SERVER_FILE = args.servers_file
        except ValueError as exc:
            parser.error(str(exc))

    elif args.server:

        configs.append(
            StdioServerConfig(
                name="local",
                command=args.server,
                args=args.server_args or [],
                cwd=args.cwd,
            )
        )

    elif args.server_args or args.cwd:

        parser.error(
            "--server-arg/--cwd require --server to also be given."
        )

    elif not args.remote_servers:

        # No server-related CLI input at all: fall back to the
        # persisted servers-file location, if the user has set one.
        persisted_servers_file = get_user_setting(
            "servers-file"
        )

        if persisted_servers_file:

            try:
                configs.extend(
                    load_server_configs(persisted_servers_file)
                )
                _RESOLVED_SERVER_FILE = persisted_servers_file
            except ValueError as exc:
                parser.error(
                    "Failed to load the persisted servers-file "
                    f"'{persisted_servers_file}' (set via "
                    f"`mcpeanut config set servers-file`): {exc}"
                )

    for entry in args.remote_servers or []:

        name, separator, url = entry.partition("=")

        if not separator or not name.strip() or not url.strip():
            parser.error(
                f"--remote must be NAME=URL, got: {entry!r}"
            )

        configs.append(
            RemoteServerConfig(
                name=name.strip(),
                url=url.strip(),
            )
        )

    if not configs:
        parser.error(
            "No MCP servers configured. Use --servers-file, "
            "--server (with --server-arg/--cwd as needed), and/or "
            "--remote NAME=URL to register at least one MCP server, "
            "or persist a default with "
            "`mcpeanut config set servers-file <path>`."
        )

    return configs


def _build_orchestration_config(
    args,
    logging_config: LoggingConfig,
) -> OrchestrationConfig:
    """Resolve OrchestrationConfig from CLI args."""

    return OrchestrationConfig(
        planner_model=args.planner_model or "",
        tool_matcher_model=args.tool_matcher_model or "",
        synthesizer_model=args.synthesizer_model or "",
        max_plan_steps=args.max_plan_steps,
        max_planner_retries=args.max_planner_retries,
        max_step_retries=args.max_step_retries,
        max_replans=args.max_replans,
        context_max_chars=args.context_max_chars,
        parallel_workers=args.parallel_workers,
        logging=logging_config,
    )
