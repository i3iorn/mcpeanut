"""mcpeanut's own configuration.

Every default the application ships with is read from
`mcpeanut.yaml` (see that file for the authoritative values and
comments); nothing in this package hardcodes a default twice.

The package is split by *kind* of configuration rather than kept
in one module:

    runtime.py               loads mcpeanut.yaml and exposes the
                             scalar defaults (models, timeouts,
                             display, system prompt)
    servers.py               MCP server registration — the stdio /
                             remote / tcp dataclasses and the
                             --servers-file loader
    logging_config.py        LoggingConfig
    orchestration_config.py  OrchestrationConfig

Everything is re-exported here, so `from mcpeanut.config import X`
keeps working regardless of which module X actually lives in.
That indirection is deliberate: it lets the layout change without
touching call sites across the codebase.
"""

from __future__ import annotations

from .runtime import (
    CLI_COLUMNS,
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MAX_MESSAGES,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_RETRY_BASE_DELAY,
    DEFAULT_RETRY_MAX_ATTEMPTS,
    DEFAULT_TEMPERATURE,
    MAX_TOOL_RESULT_CHARS,
    MCP_TOOL_CALL_TIMEOUT,
    MIN_COLUMNS,
    SHOW_SPINNER,
    STOP_KEY,
    SYSTEM_PROMPT,
    VERBOSITY,
)
from .servers import (
    RemoteServerConfig,
    ServerConfig,
    StdioServerConfig,
    TcpServerConfig,
    load_server_configs,
)
from .logging_config import LoggingConfig
from .orchestration_config import OrchestrationConfig
from .daemon_config import DaemonConfig
from .user import (
    USER_OPTIONS,
    get_user_setting,
    load_user_settings,
    set_user_setting,
    unset_user_setting,
    user_settings_path,
)

# Provider construction deliberately does NOT live here. Every
# provider adapter imports this package (e.g. ModelSettings reads
# DEFAULT_REQUEST_TIMEOUT), so a factory here that imported the
# adapters would be a circular import. It lives in
# mcpeanut.providers instead; this package owns only the
# `llm.provider` string, as DEFAULT_PROVIDER above.

__all__ = [
    "DEFAULT_PROVIDER",
    "DEFAULT_MODEL",
    "DEFAULT_CONTEXT_LENGTH",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_REQUEST_TIMEOUT",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_RETRY_MAX_ATTEMPTS",
    "DEFAULT_RETRY_BASE_DELAY",
    "CLI_COLUMNS",
    "MIN_COLUMNS",
    "VERBOSITY",
    "SHOW_SPINNER",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_MAX_MESSAGES",
    "SYSTEM_PROMPT",
    "MCP_TOOL_CALL_TIMEOUT",
    "MAX_TOOL_RESULT_CHARS",
    "STOP_KEY",
    "StdioServerConfig",
    "RemoteServerConfig",
    "TcpServerConfig",
    "ServerConfig",
    "load_server_configs",
    "LoggingConfig",
    "OrchestrationConfig",
    "DaemonConfig",
    "USER_OPTIONS",
    "get_user_setting",
    "load_user_settings",
    "set_user_setting",
    "unset_user_setting",
    "user_settings_path",
]
