from __future__ import annotations

import json
import logging

import pytest

from mcpeanut.config import LoggingConfig
from mcpeanut.logging import TRACE, get_logger
from mcpeanut.logging.configure import configure_app_logging


def test_trace_is_below_debug():
    assert TRACE < logging.DEBUG


def test_trace_level_name_is_registered():
    assert logging.getLevelName(TRACE) == "TRACE"


def test_every_logger_has_a_trace_method():
    """logging.Logger is patched directly, so this must hold for
    any logger — not just ones created after the patch is applied."""

    logger = get_logger("some.arbitrary.component")

    assert hasattr(logger, "trace")


def test_trace_call_does_not_raise_at_any_level():

    logger = get_logger("trace_smoke_test")
    logger.setLevel(logging.INFO)

    # Must be a silent no-op when TRACE is filtered out, not an
    # error — this is the same contract debug()/info()/etc. have.
    logger.trace("this should be filtered out")


def test_log_level_trace_is_accepted_by_logging_config(tmp_path):

    config = LoggingConfig(
        log_file=str(tmp_path / "test.log"),
        log_format="json",
        log_level="trace",
        max_bytes=1_000_000,
        backup_count=1,
    )

    assert config.log_level == "trace"


def test_log_level_still_rejects_unknown_values(tmp_path):

    with pytest.raises(ValueError, match="log_level"):
        LoggingConfig(
            log_file=str(tmp_path / "test.log"),
            log_format="json",
            log_level="VERBOSE",
            max_bytes=1_000_000,
            backup_count=1,
        )


def test_configure_app_logging_lets_trace_messages_reach_a_trace_handler(tmp_path):
    """Regression lock: configure_app_logging() previously hardcoded
    the app logger itself to logging.DEBUG, which is *above* TRACE.
    A logger's own level is a hard floor — anything below it never
    reaches any handler, no matter what that handler's own level
    is — so every TRACE call was silently discarded before it could
    reach a handler configured with --log-level TRACE, making the
    whole feature inert in the one config that's supposed to enable
    it."""

    log_path = tmp_path / "trace_test.log"

    config = LoggingConfig(
        log_file=str(log_path),
        log_format="json",
        log_level="TRACE",
        max_bytes=1_000_000,
        backup_count=1,
    )

    app_logger = configure_app_logging(config)

    logger = get_logger("trace_regression_test")
    logger.trace("a trace-level message", extra={"event": "trace_regression"})

    for handler in app_logger.handlers:
        handler.flush()

    lines = [line for line in log_path.read_text().splitlines() if line]
    records = [json.loads(line) for line in lines]

    assert any(
        record["level"] == "TRACE" and record["message"] == "a trace-level message"
        for record in records
    )


def test_configure_app_logging_still_filters_below_the_configured_level(tmp_path):
    """The fix for the bug above must not make the app logger itself
    the only gate — a handler configured at INFO should still drop
    DEBUG/TRACE records, exactly as before."""

    log_path = tmp_path / "info_test.log"

    config = LoggingConfig(
        log_file=str(log_path),
        log_format="json",
        log_level="INFO",
        max_bytes=1_000_000,
        backup_count=1,
    )

    app_logger = configure_app_logging(config)

    logger = get_logger("info_filter_test")
    logger.trace("should not appear")
    logger.debug("should not appear either")
    logger.info("should appear", extra={"event": "info_filter_test"})

    for handler in app_logger.handlers:
        handler.flush()

    lines = [line for line in log_path.read_text().splitlines() if line]
    records = [json.loads(line) for line in lines]

    assert len(records) == 1
    assert records[0]["level"] == "INFO"
    assert records[0]["message"] == "should appear"
