import logging
from .handler import create_handler
from .levels import TRACE
from ..config import LoggingConfig

APP_LOGGER_NAME = "mcpeanut"

def configure_app_logging(config: LoggingConfig) -> logging.Logger:
    logger = logging.getLogger(APP_LOGGER_NAME)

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
        if getattr(handler, "_mcpeanut_managed", False):
            logger.removeHandler(handler)
            handler.close()

    logger.addHandler(create_handler(config))
    return logger
