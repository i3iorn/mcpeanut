import logging
from .handler import create_handler
from ..config import LoggingConfig

APP_LOGGER_NAME = "mcpeanut"

def configure_app_logging(config: LoggingConfig) -> logging.Logger:
    logger = logging.getLogger(APP_LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # Remove managed handlers
    for handler in list(logger.handlers):
        if getattr(handler, "_mcpeanut_managed", False):
            logger.removeHandler(handler)
            handler.close()

    logger.addHandler(create_handler(config))
    return logger
