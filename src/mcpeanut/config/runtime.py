from __future__ import annotations

from typing import Any

from . import _loader

# ============================================================
# Load mcpeanut.yaml (at import, and again on reload_config())
# ============================================================
#
# This module is the single place mcpeanut's own configuration
# lives — every default below is read from config/mcpeanut.yaml
# (see that file for the authoritative values and comments).
# Nothing in this package hardcodes a default a second time.
#
# reload_config() re-reads the YAML and updates the section dicts
# IN PLACE, so modules that imported a section dict object (e.g.
# daemon_config's _DAEMON_SECTION) observe fresh values. Scalar
# constants are recomputed in this module's namespace; names
# already imported elsewhere (`from ... import DEFAULT_MODEL`)
# keep their import-time values, by Python's import semantics.
#

_RAW = _loader.load_raw_config()

_LLM = _loader.section(_RAW, "llm")
_LLM_DEFAULT = _loader.section(_LLM, "default")
_LLM_PLANNER = _loader.section(_LLM, "planner")
_LLM_TOOL_MATCHER = _loader.section(_LLM, "tool_matcher")
_LLM_SYNTHESIZER = _loader.section(_LLM, "synthesizer")

_AGENT_LOOP = _loader.section(_RAW, "agent_loop")
_PIPELINE_SECTION = _loader.section(_RAW, "pipeline")
_TOOLS_SECTION = _loader.section(_RAW, "tools")
_BUILTIN_TOOLS_SECTION = _loader.section(_RAW, "builtin_tools")
_LOCAL_DISCOVERY_SECTION = _loader.section(_RAW, "local_discovery")
_INTERACTIVE_SECTION = _loader.section(_RAW, "interactive")
_DISPLAY = _loader.section(_RAW, "display")
_LOGGING_SECTION = _loader.section(_RAW, "logging")
_DAEMON_SECTION = _loader.section(_RAW, "daemon")
_PROMPTS = _loader.section(_RAW, "prompts")

_SECTION_NAMES = {
    "_LLM": "llm",
    "_AGENT_LOOP": "agent_loop",
    "_PIPELINE_SECTION": "pipeline",
    "_TOOLS_SECTION": "tools",
    "_BUILTIN_TOOLS_SECTION": "builtin_tools",
    "_LOCAL_DISCOVERY_SECTION": "local_discovery",
    "_INTERACTIVE_SECTION": "interactive",
    "_DISPLAY": "display",
    "_LOGGING_SECTION": "logging",
    "_DAEMON_SECTION": "daemon",
    "_PROMPTS": "prompts",
}

_SUBSECTION_NAMES = {
    "_LLM_DEFAULT": "default",
    "_LLM_PLANNER": "planner",
    "_LLM_TOOL_MATCHER": "tool_matcher",
    "_LLM_SYNTHESIZER": "synthesizer",
}


def _require(section: dict[str, Any], key: str, section_name: str) -> Any:
    return _loader.require(section, key, section_name=section_name)


def get_prompt(name: str) -> str:
    """Return one versioned orchestration prompt from mcpeanut.yaml."""

    return str(_require(_PROMPTS, name, "prompts")).strip()


def _refresh_section(current: dict[str, Any], new_section: dict[str, Any]) -> None:
    """Mutate *current* in place so existing importers see fresh values."""
    current.clear()
    current.update(new_section)


def reload_config() -> dict[str, Any]:
    """Re-read mcpeanut.yaml and refresh all sections/scalars in place.

    Returns the (same-object) raw config dict. Raises whatever the
    loader raises for a missing/invalid file, leaving current
    values untouched (the refresh only runs after a successful load).
    """
    new_raw = _loader.load_raw_config()
    _RAW.clear()
    _RAW.update(new_raw)
    for global_name, section_name in _SECTION_NAMES.items():
        _refresh_section(
            globals()[global_name], _loader.section(_RAW, section_name)
        )
    for global_name, section_name in _SUBSECTION_NAMES.items():
        _refresh_section(
            globals()[global_name], _loader.section(_LLM, section_name)
        )
    _apply_scalars()
    return _RAW


# ============================================================
# Scalar defaults derived from the sections above
# ============================================================

_SCALAR_NAMES = (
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
    "VERBOSITY",
    "SHOW_SPINNER",
    "SYSTEM_PROMPT",
    "MCP_TOOL_CALL_TIMEOUT",
    "MAX_TOOL_RESULT_CHARS",
    "TOOL_ALLOWLIST",
    "TOOL_DENYLIST",
    "REQUIRE_TOOL_APPROVAL_FOR_MUTATIONS",
    "BUILTIN_LIST_MAX_ENTRIES",
    "BUILTIN_READ_MAX_LINES",
    "BUILTIN_READ_MAX_CHARS",
    "BUILTIN_SEARCH_MAX_RESULTS",
    "BUILTIN_SEARCH_MAX_FILE_BYTES",
    "BUILTIN_IGNORED_DIRS",
    "LOCAL_DISCOVERY_TIMEOUT",
    "LOCAL_DISCOVERY_ENDPOINTS",
    "STOP_KEY",
    "SHOW_STATUS_BAR",
)


def _apply_scalars() -> None:
    g = globals()
    g["DEFAULT_PROVIDER"] = _require(_LLM, "provider", "llm")

    g["DEFAULT_MODEL"] = _require(_LLM_DEFAULT, "model", "llm.default")
    g["DEFAULT_CONTEXT_LENGTH"] = _require(
        _LLM_DEFAULT, "context_length", "llm.default"
    )
    g["DEFAULT_MAX_OUTPUT_TOKENS"] = _require(
        _LLM_DEFAULT, "max_output_tokens", "llm.default"
    )
    g["DEFAULT_REQUEST_TIMEOUT"] = float(_require(_LLM, "request_timeout", "llm"))

    _temperature = _require(_LLM, "temperature", "llm")
    g["DEFAULT_TEMPERATURE"] = (
        float(_temperature) if _temperature is not None else None
    )

    g["DEFAULT_RETRY_MAX_ATTEMPTS"] = _require(_LLM, "retry_max_attempts", "llm")
    g["DEFAULT_RETRY_BASE_DELAY"] = float(
        _require(_LLM, "retry_base_delay", "llm")
    )

    g["CLI_COLUMNS"] = _require(_DISPLAY, "columns", "display")
    g["MIN_COLUMNS"] = _require(_DISPLAY, "min_columns", "display")
    g["DEFAULT_MAX_ITERATIONS"] = _require(
        _AGENT_LOOP, "max_iterations", "agent_loop"
    )
    g["DEFAULT_MAX_MESSAGES"] = _require(
        _AGENT_LOOP, "max_messages", "agent_loop"
    )
    g["DEFAULT_MAX_SESSION_NOTES_CHARS"] = _require(
        _AGENT_LOOP, "max_session_notes_chars", "agent_loop"
    )
    g["DEFAULT_MAX_EMPTY_RETRIES"] = _require(
        _AGENT_LOOP, "max_empty_retries", "agent_loop"
    )
    g["DEFAULT_NO_PROGRESS_LIMIT"] = _require(
        _AGENT_LOOP, "no_progress_limit", "agent_loop"
    )
    g["DEFAULT_BUDGET_WARNING_ITERS"] = _require(
        _AGENT_LOOP, "budget_warning_iters", "agent_loop"
    )
    g["LESSONS_FILE"] = _require(
        _PIPELINE_SECTION, "lessons_file", "pipeline"
    )
    g["LESSON_MAX_INJECTED"] = _require(
        _PIPELINE_SECTION, "lesson_max_injected", "pipeline"
    )
    g["LESSON_CONTEXT_CHARS"] = _require(
        _PIPELINE_SECTION, "lesson_context_chars", "pipeline"
    )
    g["LESSON_MAX_AGE_DAYS"] = _require(
        _PIPELINE_SECTION, "lesson_max_age_days", "pipeline"
    )
    g["VERBOSITY"] = _require(_DISPLAY, "verbosity", "display")
    g["SHOW_SPINNER"] = _require(_DISPLAY, "spinner", "display")

    _system_prompt_raw = _require(_RAW, "system_prompt", "")
    g["SYSTEM_PROMPT"] = (_system_prompt_raw or "").strip()

    # Tool-call execution behavior, shared by the plain runner loop
    # and the orchestration pipeline.
    g["MCP_TOOL_CALL_TIMEOUT"] = float(
        _require(_TOOLS_SECTION, "call_timeout", "tools")
    )
    g["MAX_TOOL_RESULT_CHARS"] = _require(
        _TOOLS_SECTION, "max_result_chars", "tools"
    )
    g["TOOL_ALLOWLIST"] = tuple(
        str(item) for item in _require(_TOOLS_SECTION, "allow", "tools")
    )
    g["TOOL_DENYLIST"] = tuple(
        str(item) for item in _require(_TOOLS_SECTION, "deny", "tools")
    )
    g["REQUIRE_TOOL_APPROVAL_FOR_MUTATIONS"] = bool(
        _require(_TOOLS_SECTION, "require_approval_for_mutations", "tools")
    )

    # Built-in (in-process) workspace tools work without external
    # MCP servers; their caps live here like every other default.
    g["BUILTIN_LIST_MAX_ENTRIES"] = _require(
        _BUILTIN_TOOLS_SECTION, "list_max_entries", "builtin_tools"
    )
    g["BUILTIN_READ_MAX_LINES"] = _require(
        _BUILTIN_TOOLS_SECTION, "read_max_lines", "builtin_tools"
    )
    g["BUILTIN_READ_MAX_CHARS"] = _require(
        _BUILTIN_TOOLS_SECTION, "read_max_chars", "builtin_tools"
    )
    g["BUILTIN_SEARCH_MAX_RESULTS"] = _require(
        _BUILTIN_TOOLS_SECTION, "search_max_results", "builtin_tools"
    )
    g["BUILTIN_SEARCH_MAX_FILE_BYTES"] = _require(
        _BUILTIN_TOOLS_SECTION, "search_max_file_bytes", "builtin_tools"
    )
    g["BUILTIN_IGNORED_DIRS"] = tuple(
        str(item)
        for item in _require(
            _BUILTIN_TOOLS_SECTION, "ignored_dirs", "builtin_tools"
        )
    )

    # Local model-server discovery endpoints, probed in order.
    g["LOCAL_DISCOVERY_TIMEOUT"] = float(
        _require(
            _LOCAL_DISCOVERY_SECTION, "probe_timeout", "local_discovery"
        )
    )
    raw_endpoints = _require(
        _LOCAL_DISCOVERY_SECTION, "endpoints", "local_discovery"
    )
    if not isinstance(raw_endpoints, list):
        raise RuntimeError(
            "local_discovery.endpoints in mcpeanut.yaml must be a list."
        )
    endpoints: list[dict[str, str]] = []
    for entry in raw_endpoints:
        if not isinstance(entry, dict):
            raise RuntimeError(
                "Each local_discovery.endpoints entry must be a mapping."
            )
        url = str(entry.get("url", "")).strip().rstrip("/")
        if not url.lower().startswith(("http://", "https://")):
            raise RuntimeError(
                "local_discovery endpoint url must start with http:// "
                f"or https://, got {url!r}."
            )
        protocol = str(entry.get("protocol", "auto")).strip().lower()
        if protocol not in ("auto", "ollama", "openai"):
            raise RuntimeError(
                "local_discovery endpoint protocol must be auto, "
                f"ollama, or openai, got {protocol!r}."
            )
        label = str(
            entry.get("label") or entry.get("name") or url
        ).strip()
        endpoints.append(
            {"label": label, "url": url, "protocol": protocol}
        )
    g["LOCAL_DISCOVERY_ENDPOINTS"] = tuple(endpoints)

    g["STOP_KEY"] = _require(_INTERACTIVE_SECTION, "stop_key", "interactive")
    g["SHOW_STATUS_BAR"] = _require(
        _INTERACTIVE_SECTION, "show_status_bar", "interactive"
    )


_apply_scalars()
