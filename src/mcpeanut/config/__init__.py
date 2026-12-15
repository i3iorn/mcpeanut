"""mcpeanut's own configuration.

Every default the application ships with is read from
`mcpeanut.yaml` (see that file for the authoritative values and
comments); nothing in this package hardcodes a default twice.

The package is split by *kind* of configuration rather than kept
in one module:

    runtime.py               loads mcpeanut.yaml and exposes the
                             scalar defaults (models, timeouts,
                             display, system prompt)
    servers.py               --servers-file loader (server config
                             types live in peanut_mcp)
    logging_config.py        load_logging_config() -> peanut_logging.LoggingConfig
    orchestration_config.py  OrchestrationConfig
    daemon_config.py         DaemonConfig
    user.py                  persistent per-user settings

Server config dataclasses (Stdio/Remote/Tcp) live in peanut_mcp and
LoggingConfig in peanut_logging; this package owns only mcpeanut's
YAML policy for them.

Everything is re-exported here, so `from mcpeanut.config import X`
keeps working regardless of which module X actually lives in.
That indirection is deliberate: it lets the layout change without
touching call sites across the codebase.
"""

from __future__ import annotations

from .runtime import (
    CLI_COLUMNS,
    DEFAULT_CONTEXT_LENGTH,
    get_prompt,
    DEFAULT_BUDGET_WARNING_ITERS,
    DEFAULT_MAX_EMPTY_RETRIES,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MAX_MESSAGES,
    DEFAULT_MAX_SESSION_NOTES_CHARS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    DEFAULT_NO_PROGRESS_LIMIT,
    LESSON_CONTEXT_CHARS,
    LESSON_MAX_AGE_DAYS,
    LESSONS_FILE,
    LESSON_MAX_INJECTED,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_RETRY_BASE_DELAY,
    DEFAULT_RETRY_MAX_ATTEMPTS,
    DEFAULT_TEMPERATURE,
    MAX_TOOL_RESULT_CHARS,
    MCP_TOOL_CALL_TIMEOUT,
    REQUIRE_TOOL_APPROVAL_FOR_MUTATIONS,
    BUILTIN_IGNORED_DIRS,
    BUILTIN_LIST_MAX_ENTRIES,
    BUILTIN_READ_MAX_CHARS,
    BUILTIN_READ_MAX_LINES,
    BUILTIN_SEARCH_MAX_FILE_BYTES,
    BUILTIN_SEARCH_MAX_RESULTS,
    LOCAL_DISCOVERY_ENDPOINTS,
    LOCAL_DISCOVERY_TIMEOUT,
    TOOL_ALLOWLIST,
    TOOL_DENYLIST,
    MIN_COLUMNS,
    SHOW_SPINNER,
    SHOW_STATUS_BAR,
    STOP_KEY,
    SYSTEM_PROMPT,
    VERBOSITY,
    reload_config,
)
from .servers import load_server_configs
from .logging_config import load_logging_config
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
# peanut_providers instead; this package owns only the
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
    "get_prompt",
    "SHOW_SPINNER",
    "SHOW_STATUS_BAR",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_MAX_MESSAGES",
    "DEFAULT_MAX_SESSION_NOTES_CHARS",
    "DEFAULT_MAX_EMPTY_RETRIES",
    "DEFAULT_NO_PROGRESS_LIMIT",
    "DEFAULT_BUDGET_WARNING_ITERS",
    "LESSONS_FILE",
    "LESSON_MAX_INJECTED",
    "LESSON_CONTEXT_CHARS",
    "LESSON_MAX_AGE_DAYS",
    "SYSTEM_PROMPT",
    "MCP_TOOL_CALL_TIMEOUT",
    "MAX_TOOL_RESULT_CHARS",
    "TOOL_ALLOWLIST",
    "TOOL_DENYLIST",
    "REQUIRE_TOOL_APPROVAL_FOR_MUTATIONS",
    "BUILTIN_IGNORED_DIRS",
    "BUILTIN_LIST_MAX_ENTRIES",
    "BUILTIN_READ_MAX_CHARS",
    "BUILTIN_READ_MAX_LINES",
    "BUILTIN_SEARCH_MAX_FILE_BYTES",
    "BUILTIN_SEARCH_MAX_RESULTS",
    "LOCAL_DISCOVERY_ENDPOINTS",
    "LOCAL_DISCOVERY_TIMEOUT",
    "STOP_KEY",
    "load_server_configs",
    "load_logging_config",
    "reload_config",
    "OrchestrationConfig",
    "DaemonConfig",
    "USER_OPTIONS",
    "get_user_setting",
    "load_user_settings",
    "set_user_setting",
    "unset_user_setting",
    "user_settings_path",
]
