import logging

APP_LOGGER_NAME = "mcpeanut"

def get_logger(component: str) -> logging.Logger:
    return logging.getLogger(f"{APP_LOGGER_NAME}.{component}")
