from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

# The shipped mcpeanut.yaml lives inside the package itself, so
# that it resolves identically from a checkout and an install.
PACKAGED_CONFIG_DIR = (
    Path(__file__).resolve().parents[1] / "src" / "mcpeanut" / "config"
)

# configure_app_logging() sets `propagate = False` on this logger
# and installs its own handler. Both are global-state mutations
# that, left unteared-down, silently break every later test that
# asserts on caplog (records stop reaching the root handler).
APP_LOGGER_NAME = "mcpeanut"


@pytest.fixture(autouse=True)
def _isolate_runtime(tmp_path, monkeypatch):
    """Point config and log output somewhere predictable.

    `config/_loader.resolve_config_dir` already honours
    MCPEANUT_CONFIG_DIR, so tests read the checkout's own
    mcpeanut.yaml rather than depending on the working
    directory. Logs go to a temp dir so a test run never writes
    into the checkout.
    """

    monkeypatch.setenv(
        "MCPEANUT_CONFIG_DIR",
        str(PACKAGED_CONFIG_DIR),
    )

    monkeypatch.chdir(tmp_path)

    os.makedirs(tmp_path / "logs", exist_ok=True)


@pytest.fixture(autouse=True)
def _restore_app_logger():
    """Reset the app-wide logger after every test.

    configure_app_logging() permanently sets `propagate = False`
    on the 'mcpeanut' logger and swaps in a file handler. Untorn,
    that hides every later 'mcpeanut' log record from pytest's
    caplog, which listens at the root logger — silently breaking
    any subsequent caplog assertion. Tests snapshot before, and
    this fixture restores a clean, propagating, handler-less
    logger each time.
    """

    yield

    app_logger = logging.getLogger(APP_LOGGER_NAME)

    for handler in list(app_logger.handlers):
        app_logger.removeHandler(handler)
        handler.close()

    app_logger.propagate = True
    app_logger.setLevel(logging.NOTSET)
