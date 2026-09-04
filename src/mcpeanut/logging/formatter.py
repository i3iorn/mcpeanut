from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Mapping

from .redaction import redact


RESERVED_FIELDS = {
    "timestamp",
    "level",
    "logger",
    "message",
    "module",
    "function",
    "line",
    "process",
    "thread",
    "run_id",
    "event",
    "exception",
}

LOGRECORD_FIELDS = {
    "name", "msg", "args", "levelname", "levelno",
    "pathname", "filename", "module", "exc_info",
    "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated",
    "thread", "threadName", "process", "processName",
    "taskName"
}



class JSONLFormatter(logging.Formatter):
    """Format each log record as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        # ------------------------------------------------------------
        # Timestamp
        # ------------------------------------------------------------
        timestamp = (
            datetime.fromtimestamp(record.created, tz=timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )

        # ------------------------------------------------------------
        # Base payload
        # ------------------------------------------------------------
        payload: dict[str, Any] = {
            "timestamp": timestamp,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # ------------------------------------------------------------
        # Inject run_id (from LoggingContextFilter)
        # ------------------------------------------------------------
        run_id = getattr(record, "run_id", None)
        if run_id is not None:
            payload["run_id"] = run_id

        # ------------------------------------------------------------
        # Include all extra={...} fields
        # ------------------------------------------------------------
        # record.__dict__ contains:
        # - standard LogRecord fields
        # - extra fields passed via logger.info(..., extra={...})
        for key, value in record.__dict__.items():
            if key in RESERVED_FIELDS:
                continue

            # Skip built-in LogRecord attributes
            if key in LOGRECORD_FIELDS:
                continue

            # Skip private/internal attributes
            if key.startswith("_"):
                continue

            payload[key] = redact(value, key=key)

        # ------------------------------------------------------------
        # Exception formatting
        # ------------------------------------------------------------
        if record.exc_info:
            exc_type, exc_value, _ = record.exc_info

            payload["exception"] = {
                "type": exc_type.__name__ if exc_type else "UnknownException",
                "message": str(exc_value) if exc_value is not None else "",
                "traceback": self.formatException(record.exc_info),
            }

        # ------------------------------------------------------------
        # JSON output
        # ------------------------------------------------------------
        return json.dumps(payload, default=str, ensure_ascii=False)
