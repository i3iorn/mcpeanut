from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

from .config import LoggingConfig
from .filters import LoggingContextFilter
from .formatter import JSONLFormatter


MANAGED_HANDLER_ATTRIBUTE = "_peanut_logging_managed"


def create_handler(
    config: LoggingConfig,
) -> logging.Handler:
    """
    Create the configured application log handler.

    Returns a NullHandler when persistent file logging is disabled.
    """
    if not config.log_file:
        handler: logging.Handler = logging.NullHandler()
    else:
        path = Path(config.log_file)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        handler = logging.handlers.RotatingFileHandler(
            path,
            maxBytes=config.max_bytes,
            backupCount=config.backup_count,
            encoding="utf-8",
            delay=True,
        )

    handler.setLevel(config.log_level.upper())

    if config.log_file and config.log_format == "json":
        handler.setFormatter(JSONLFormatter())

    elif config.log_file:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-8s "
                "%(name)s: %(message)s"
            )
        )

    handler.addFilter(LoggingContextFilter())

    setattr(
        handler,
        MANAGED_HANDLER_ATTRIBUTE,
        True,
    )

    return handler
