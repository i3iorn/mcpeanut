from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILE_NAME = "mcpeanut.yaml"

CONFIG_DIR_ENV_VAR = "MCPEANUT_CONFIG_DIR"


def _repo_config_dir() -> Path:
    """
    The config/ directory shipped alongside this repo:
    <repo_root>/config, computed relative to this file
    (src/mcpeanut/config/_loader.py -> repo root is 3 parents up).
    """

    return Path(__file__).resolve().parents[3] / "config"


def resolve_config_dir() -> Path:
    """
    Resolve the directory mcpeanut.yaml is loaded from.

    MCPEANUT_CONFIG_DIR, if set, takes priority over the
    repo-relative default. This is the only override point:
    there is deliberately no --config-dir CLI flag, since that
    would need a two-pass argument parse (the parser's own
    --help defaults are themselves loaded from this file).
    """

    env_value = os.environ.get(CONFIG_DIR_ENV_VAR)

    if env_value:
        return Path(env_value)

    return _repo_config_dir()


def load_raw_config() -> dict[str, Any]:
    """Load and parse mcpeanut.yaml into a plain dict."""

    config_dir = resolve_config_dir()
    config_path = config_dir / CONFIG_FILE_NAME

    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(
            f"Unable to read mcpeanut configuration at "
            f"'{config_path}': {exc}. Set the "
            f"{CONFIG_DIR_ENV_VAR} environment variable to point "
            f"at a directory containing '{CONFIG_FILE_NAME}'."
        ) from exc

    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise RuntimeError(
            f"'{config_path}' is not valid YAML: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise RuntimeError(
            f"'{config_path}' must contain a YAML mapping at the "
            "top level."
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
