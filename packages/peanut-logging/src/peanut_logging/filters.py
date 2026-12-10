from __future__ import annotations

import logging

from .context import get_run_id


class LoggingContextFilter(logging.Filter):
    """
    Inject application-wide logging context into each LogRecord.

    Currently this consists of the current run ID. Keeping this as
    a filter makes it easy to add additional context later without
    coupling the formatter to ContextVars.
    """

    def filter(
        self,
        record: logging.LogRecord,
    ) -> bool:
        record.run_id = get_run_id()

        return True
