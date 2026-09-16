from __future__ import annotations

from dataclasses import dataclass

from .runtime import _LOGGING_SECTION, _require

# ============================================================
# Orchestration structured logging
# ============================================================

_VALID_LOG_LEVELS = {
    "TRACE",
    "DEBUG",
    "INFO",
    "WARNING",
    "ERROR",
    "CRITICAL",
}


@dataclass(frozen=True, slots=True)
class LoggingConfig:
    """
    Configuration for app-wide structured file logging (see
    logging/) — always active, not just in --orchestrate mode.

    This is for after-the-fact investigation only — it never
    prints to the terminal. Real-time terminal progress is
    controlled separately, by -v/-vv/-vvv (see Verbosity in
    output/verbosity.py).
    """

    log_file: str | None = _require(_LOGGING_SECTION, "log_file", "logging")
    log_format: str = _require(_LOGGING_SECTION, "log_format", "logging")
    log_level: str = _require(_LOGGING_SECTION, "log_level", "logging")
    max_bytes: int = _require(_LOGGING_SECTION, "max_bytes", "logging")
    backup_count: int = _require(
        _LOGGING_SECTION, "backup_count", "logging"
    )

    def __post_init__(self) -> None:

        valid_formats = {"json", "text"}

        if self.log_format not in valid_formats:
            raise ValueError(
                f"log_format must be one of {sorted(valid_formats)}, "
                f"got {self.log_format!r}."
            )

        if self.log_level.upper() not in _VALID_LOG_LEVELS:
            raise ValueError(
                f"log_level must be one of {sorted(_VALID_LOG_LEVELS)}, "
                f"got {self.log_level!r}."
            )

        if self.max_bytes <= 0:
            raise ValueError(
                "max_bytes must be greater than zero."
            )

        if self.backup_count < 0:
            raise ValueError(
                "backup_count cannot be negative."
            )


