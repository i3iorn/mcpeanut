from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from ..logging import get_logger

_logger = get_logger("config.loader")

CONFIG_FILE_NAME = "mcpeanut.yaml"

CONFIG_DIR_ENV_VAR = "MCPEANUT_CONFIG_DIR"


def _packaged_config_dir() -> Path:
    """
    The directory holding the mcpeanut.yaml shipped with the
    package — which is simply the directory this module lives in.

    mcpeanut.yaml sits inside `mcpeanut.config` (not at the repo
    root) precisely so this resolves identically from a source
    checkout and from an installed package. The previous
    repo-relative walk (`parents[3] / "config"`) only worked from
    a checkout: installed, it pointed at a nonexistent directory
    beside site-packages, so every entry point died at import.

    Shipping it requires the [tool.setuptools.package-data] entry
    in pyproject.toml; without that the file is absent from the
    wheel and load_raw_config() raises its "unable to read" error.
    """

    return Path(__file__).resolve().parent


def resolve_config_dir() -> Path:
    """
    Resolve the directory mcpeanut.yaml is loaded from.

    MCPEANUT_CONFIG_DIR, if set, takes priority over the
    packaged default — that is how a user points an installed
    mcpeanut at their own edited copy. It is the only override
    point: there is deliberately no --config-dir CLI flag, since
    that would need a two-pass argument parse (the parser's own
    --help defaults are themselves loaded from this file).
    """

    env_value = os.environ.get(CONFIG_DIR_ENV_VAR)

    if env_value:
        _logger.debug(
            "Using %s override for the config directory.",
            CONFIG_DIR_ENV_VAR,
            extra={
                "event": "config_dir_override",
                "config_dir": env_value,
            },
        )
        return Path(env_value)

    return _packaged_config_dir()


VALID_TOP_KEYS = {
    "llm", "agent_loop", "pipeline", "tools",
    "interactive", "display", "logging", "system_prompt",
}

def load_raw_config() -> dict[str, Any]:
    """Load and parse mcpeanut.yaml into a plain dict."""

    config_dir = resolve_config_dir()
    config_path = config_dir / CONFIG_FILE_NAME

    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except OSError as exc:

        _logger.error(
            "Unable to read mcpeanut.yaml.",
            extra={
                "event": "config_load_failed",
                "config_path": str(config_path),
                "error": str(exc),
            },
        )

        raise RuntimeError(
            f"Unable to read mcpeanut configuration at "
            f"'{config_path}': {exc}. Set the "
            f"{CONFIG_DIR_ENV_VAR} environment variable to point "
            f"at a directory containing '{CONFIG_FILE_NAME}'."
        ) from exc

    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:

        _logger.error(
            "mcpeanut.yaml is not valid YAML.",
            extra={
                "event": "config_parse_failed",
                "config_path": str(config_path),
                "error": str(exc),
            },
        )

        raise RuntimeError(
            f"'{config_path}' is not valid YAML: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise RuntimeError(
            f"'{config_path}' must contain a YAML mapping at the "
            "top level."
        )

    unknown = data.keys() - VALID_TOP_KEYS
    if unknown:
        raise RuntimeError(
            f"'{config_path}' contains unknown top-level keys: "
            f"{sorted(unknown)}. Valid keys: {sorted(VALID_TOP_KEYS)}."
        )

    _logger.debug(
        "Loaded mcpeanut.yaml.",
        extra={
            "event": "config_loaded",
            "config_path": str(config_path),
            "top_level_sections": sorted(data),
        },
    )

    return data


def section(
    raw: dict[str, Any],
    name: str,
) -> dict[str, Any]:
    """Return one top-level section of the config as a dict."""

    value = raw.get(name, {})

    if value is None:
        value = {}

    if not isinstance(value, dict):
        raise RuntimeError(
            f"Config section '{name}' must be a mapping, got "
            f"{type(value).__name__}."
        )

    return value


def require(
    values: dict[str, Any],
    key: str,
    *,
    section_name: str,
) -> Any:
    """
    Fetch a required key from a config section, raising a clear
    error if it's missing.

    Deliberately no Python-side fallback value: mcpeanut.yaml is
    the single source of truth for defaults, so a missing key
    here is a config file problem, not something to silently
    paper over with a hardcoded default hiding in this module.
    """

    if key not in values:
        raise RuntimeError(
            f"mcpeanut.yaml is missing required key "
            f"'{section_name}.{key}'."
        )

    return values[key]
