import logging
from .access import set_logger_root
from .config import LoggingConfig
from .handler import create_handler
from .levels import TRACE

APP_LOGGER_NAME = "mcpeanut"


def configure_app_logging(
    config: LoggingConfig, name: str | None = None
) -> logging.Logger:
    if name is not None:
        set_logger_root(name)
    logger = logging.getLogger(name or APP_LOGGER_NAME)

    # The logger's own level is a hard floor: anything below it
    # never reaches a handler at all, regardless of the handler's
    # own level. It has to sit at or below the lowest level any
    # handler might be configured to write — TRACE, now that it
    # exists — with the handler's level (config.log_level) doing
    # the actual, configurable filtering. Hardcoding this at DEBUG
    # silently discarded every TRACE call before it could ever
    # reach a handler set to TRACE.
    logger.setLevel(TRACE)
    logger.propagate = False

    # Remove managed handlers
    for handler in list(logger.handlers):
        if getattr(handler, "_peanut_logging_managed", False) or getattr(
            handler, "_mcpeanut_managed", False
        ):
            logger.removeHandler(handler)
            handler.close()

    logger.addHandler(create_handler(config))
    return logger
