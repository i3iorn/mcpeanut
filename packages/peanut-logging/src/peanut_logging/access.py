import logging

# Default root keeps mcpeanut's historical logger tree
# ("mcpeanut.<component>") so existing log files/handlers are
# unaffected. Other applications should call set_logger_root()
# before importing consumers that create loggers at import time.
APP_LOGGER_NAME = "mcpeanut"
_root = APP_LOGGER_NAME


def set_logger_root(name: str) -> None:
    global _root
    _root = name


def get_logger(component: str) -> logging.Logger:
    return logging.getLogger(f"{_root}.{component}")
