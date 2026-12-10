from __future__ import annotations

from peanut_logging import LoggingConfig

from .runtime import _LOGGING_SECTION, _require


def load_logging_config() -> LoggingConfig:
    """Build peanut_logging.LoggingConfig from mcpeanut.yaml (``logging:``)."""
    return LoggingConfig(
        log_file=_require(_LOGGING_SECTION, "log_file", "logging"),
        log_format=_require(_LOGGING_SECTION, "log_format", "logging"),
        log_level=_require(_LOGGING_SECTION, "log_level", "logging"),
        max_bytes=_require(_LOGGING_SECTION, "max_bytes", "logging"),
        backup_count=_require(_LOGGING_SECTION, "backup_count", "logging"),
    )
