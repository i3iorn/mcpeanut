from __future__ import annotations

from typing import Any

from . import _loader

# ============================================================
# Load mcpeanut.yaml once, at import time
# ============================================================
#
# This module is the single place mcpeanut's own configuration
# lives — every default below is read from config/mcpeanut.yaml
# (see that file for the authoritative values and comments).
# Nothing in this package hardcodes a default a second time.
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
_INTERACTIVE_SECTION = _loader.section(_RAW, "interactive")
_DISPLAY = _loader.section(_RAW, "display")
_LOGGING_SECTION = _loader.section(_RAW, "logging")
_DAEMON_SECTION = _loader.section(_RAW, "daemon")


def _require(section: dict[str, Any], key: str, section_name: str) -> Any:
    return _loader.require(section, key, section_name=section_name)


# ============================================================
# LLM / runner loop / display / system prompt
# ============================================================

DEFAULT_PROVIDER: str = _require(_LLM, "provider", "llm")

DEFAULT_MODEL: str = _require(_LLM_DEFAULT, "model", "llm.default")
DEFAULT_CONTEXT_LENGTH: int = _require(
    _LLM_DEFAULT, "context_length", "llm.default"
)
DEFAULT_MAX_OUTPUT_TOKENS: int = _require(
    _LLM_DEFAULT, "max_output_tokens", "llm.default"
)
DEFAULT_REQUEST_TIMEOUT: float = float(
    _require(_LLM, "request_timeout", "llm")
)

_temperature = _require(_LLM, "temperature", "llm")
if _temperature is not None:
    DEFAULT_TEMPERATURE: float | None = float(_temperature)
else:
    DEFAULT_TEMPERATURE = None

DEFAULT_RETRY_MAX_ATTEMPTS: int = _require(
    _LLM, "retry_max_attempts", "llm"
)
DEFAULT_RETRY_BASE_DELAY: float = float(
    _require(_LLM, "retry_base_delay", "llm")
)

CLI_COLUMNS: int = _require(_DISPLAY, "columns", "display")
MIN_COLUMNS: int = _require(_DISPLAY, "min_columns", "display")
DEFAULT_MAX_ITERATIONS: int = _require(
    _AGENT_LOOP, "max_iterations", "agent_loop"
)
DEFAULT_MAX_MESSAGES: int = _require(
    _AGENT_LOOP, "max_messages", "agent_loop"
)
VERBOSITY: int = _require(_DISPLAY, "verbosity", "display")
SHOW_SPINNER: bool = _require(_DISPLAY, "spinner", "display")

_system_prompt_raw = _require(_RAW, "system_prompt", "")
SYSTEM_PROMPT: str = (_system_prompt_raw or "").strip()


# ============================================================
# Tool-call execution behavior
# ============================================================
#
# Shared by the plain runner loop and the orchestration
# pipeline: anything that goes through ToolExecutor or talks to
# an MCP server over stdio.
#

MCP_TOOL_CALL_TIMEOUT: float = float(
    _require(_TOOLS_SECTION, "call_timeout", "tools")
)
MAX_TOOL_RESULT_CHARS: int = _require(
    _TOOLS_SECTION, "max_result_chars", "tools"
)

STOP_KEY: str = _require(_INTERACTIVE_SECTION, "stop_key", "interactive")


