from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from peanut_logging import get_logger

_logger = get_logger("config.user")

# ============================================================
# Persistent user settings
# ============================================================
#
# Separate from config/mcpeanut.yaml (this repo's shipped
# defaults) and from --servers-file (per-run, explicit): this
# is a small, per-user, writable file living in the OS's
# standard per-user config location, holding only a fixed,
# predefined set of options. It exists so a user can set
# something once (e.g. `mcpeanut config set servers-file ...`)
# instead of passing the same flag on every invocation.
#
# Only the options listed in USER_OPTIONS below may be stored
# here — this is not a general-purpose config file, and writing
# (or hand-editing) an unknown key is rejected with a clear
# error rather than silently ignored.
#

USER_SETTINGS_FILE_NAME = "settings.yaml"

USER_CONFIG_DIR_ENV_VAR = "MCPEANUT_USER_CONFIG_DIR"


@dataclass(frozen=True, slots=True)
class UserOption:
    """One predefined, persistable user setting."""

    cli_key: str
    yaml_key: str
    description: str
    validate: Callable[[str], None] | None = None


def _validate_base_url(value: str) -> None:
    """Catch an invalid persisted provider endpoint URL early."""

    from urllib.parse import urlparse

    stripped = value.strip()
    try:
        parsed = urlparse(stripped)
    except ValueError as exc:
        raise ValueError(f"'{value}' is not a valid URL: {exc}") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"'{value}' must be an http:// or https:// URL with a host."
        )


def _validate_servers_file_path(value: str) -> None:
    """Catch a bad --servers-file path at `config set` time.

    Without this, a typo or a since-moved/deleted file only
    surfaces later, opaquely, the next time a bare `mcpeanut`
    invocation with no server flags of its own tries to auto-load
    it (see cli/base.py) — by then the person setting it has long
    since moved on.
    """

    path = Path(value)

    if not path.is_file():
        raise ValueError(
            f"'{value}' is not a file. --servers-file must point to "
            "an existing JSON file."
        )


USER_OPTIONS: dict[str, UserOption] = {
    option.cli_key: option
    for option in (
        UserOption(
            cli_key="servers-file",
            yaml_key="servers_file",
            description=(
                "Path to a --servers-file JSON file, loaded "
                "automatically when a run gives no --servers-file, "
                "--server, or --remote of its own."
            ),
            validate=_validate_servers_file_path,
        ),
        UserOption(
            cli_key="llm.provider",
            yaml_key="llm.provider",
            description=(
                "Default LLM provider name used by the daemon and "
                "one-shot runs (e.g. ollama, llama.cpp)."
            ),
        ),
        UserOption(
            cli_key="llm.model",
            yaml_key="llm.model",
            description=(
                "Default LLM model name used by the daemon and "
                "one-shot runs."
            ),
        ),
        UserOption(
            cli_key="llm.base_url",
            yaml_key="llm.base_url",
            description=(
                "Default model-provider endpoint URL (for Ollama or "
                "an OpenAI-compatible local server, e.g. "
                "http://127.0.0.1:8080)."
            ),
            validate=_validate_base_url,
        ),
    )
}


def _require_option(cli_key: str) -> UserOption:

    option = USER_OPTIONS.get(cli_key)

    if option is None:
        raise ValueError(
            f"Unknown persistent option '{cli_key}'. Known options: "
            f"{sorted(USER_OPTIONS)}."
        )

    return option


# ============================================================
# Locating the user settings file
# ============================================================
#
# Filesystem-agnostic per-user config location, following each
# OS's own convention (the same scheme tools like npm/pip/git
# use), overridable via MCPEANUT_USER_CONFIG_DIR for testing or
# an explicit non-default location.
#

def _default_user_config_dir() -> Path:

    if sys.platform == "win32":

        base = os.environ.get("APPDATA")

        if base:
            return Path(base) / "mcpeanut"

        return Path.home() / "AppData" / "Roaming" / "mcpeanut"

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "mcpeanut"

    # Linux and other POSIX platforms: XDG Base Directory spec.
    xdg_config_home = os.environ.get("XDG_CONFIG_HOME")

    if xdg_config_home:
        return Path(xdg_config_home) / "mcpeanut"

    return Path.home() / ".config" / "mcpeanut"


def user_config_dir() -> Path:
    """The directory the persistent user settings file lives in."""

    override = os.environ.get(USER_CONFIG_DIR_ENV_VAR)

    if override:
        return Path(override)

    return _default_user_config_dir()


def user_settings_path() -> Path:
    """Full path to the persistent user settings file."""

    return user_config_dir() / USER_SETTINGS_FILE_NAME


# ============================================================
# Reading
# ============================================================

def load_user_settings() -> dict[str, Any]:
    """
    Load persisted user settings as {yaml_key: value}.

    Returns an empty dict if no settings file exists yet — this
    is a normal, expected state, not an error.
    """

    path = user_settings_path()

    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        # File deleted between check and read, or never existed.
        return {}
    except OSError as exc:
        raise RuntimeError(
            f"Unable to read user settings at '{path}': {exc}"
        ) from exc

    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise RuntimeError(
            f"'{path}' is not valid YAML: {exc}"
        ) from exc

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise RuntimeError(
            f"'{path}' must contain a YAML mapping at the top level."
        )

    known_yaml_keys = {option.yaml_key for option in USER_OPTIONS.values()}
    unknown_keys = set(data) - known_yaml_keys

    if unknown_keys:
        raise RuntimeError(
            f"'{path}' contains unknown setting(s): {sorted(unknown_keys)}. "
            f"Known settings: {sorted(known_yaml_keys)}. This file is "
            "only meant to hold mcpeanut's predefined persistent "
            "options — remove the unknown key(s) or delete the file."
        )

    return data


def get_user_setting(cli_key: str) -> Any | None:
    """Return a persisted setting's value, or None if unset."""

    option = _require_option(cli_key)

    return load_user_settings().get(option.yaml_key)


# ============================================================
# Writing
# ============================================================

def set_user_setting(cli_key: str, value: str) -> None:
    """Persist one predefined option, keeping any others already set."""

    option = _require_option(cli_key)

    if not value.strip():
        raise ValueError(
            f"Value for '{cli_key}' cannot be empty."
        )

    if option.validate is not None:
        option.validate(value)

    settings = load_user_settings()
    settings[option.yaml_key] = value

    _write_user_settings(settings)

    _logger.info(
        "Persisted a user setting.",
        extra={"event": "user_setting_set", "key": cli_key},
    )


def unset_user_setting(cli_key: str) -> bool:
    """Remove one persisted option. Returns False if it wasn't set."""

    option = _require_option(cli_key)

    settings = load_user_settings()

    if option.yaml_key not in settings:
        return False

    del settings[option.yaml_key]

    _write_user_settings(settings)

    _logger.info(
        "Removed a persisted user setting.",
        extra={"event": "user_setting_unset", "key": cli_key},
    )

    return True


def _write_user_settings(settings: dict[str, Any]) -> None:
    path = user_settings_path()

    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(
            yaml.safe_dump(
                settings,
                sort_keys=True,
                default_flow_style=False,
            ),
            encoding="utf-8",
        )

    except OSError as exc:

        _logger.error(
            "Unable to write user settings.",
            extra={
                "event": "user_settings_write_failed",
                "path": str(path),
                "error": str(exc),
            },
        )

        raise RuntimeError(
            f"Unable to write user settings to '{path}': {exc}"
        ) from exc
