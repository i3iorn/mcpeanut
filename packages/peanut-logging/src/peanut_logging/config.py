from __future__ import annotations

from dataclasses import dataclass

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
    """Configuration for structured file logging.

    Library defaults (matching the values mcpeanut ships in its
    ``mcpeanut.yaml``); applications override any field, e.g. from
    their own config file, and pass the result to
    :func:`peanut_logging.configure_app_logging`.
    """

    log_file: str | None = "logs/mcpeanut.jsonl"
    log_format: str = "json"
    log_level: str = "INFO"
    max_bytes: int = 5000000
    backup_count: int = 3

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
            raise ValueError("max_bytes must be greater than zero.")

        if self.backup_count < 0:
            raise ValueError("backup_count cannot be negative.")
