from __future__ import annotations

import logging

# One level below DEBUG (10), so it sorts under everything else
# without disturbing the standard levels.
TRACE = 5

logging.addLevelName(TRACE, "TRACE")


def _trace(self: logging.Logger, msg: object, *args: object, **kwargs: object) -> None:
    """Log at TRACE — DEBUG++, for tight-loop diagnostics only.

    Reserve this for genuinely high-frequency spots (one line read
    off a subprocess pipe, one iteration of a hot loop) where even
    DEBUG would flood the log on a busy run. Everything else that
    would help diagnose an issue belongs at DEBUG or above — TRACE
    is the exception, not the default "more detail" level.

    Attached directly to `logging.Logger` (mirroring how the
    stdlib itself defines `debug`/`info`/...) rather than a custom
    LoggerClass, so every logger `get_logger()` returns picks it up
    for free — including ones created before this module was
    imported, since it patches the class, not a specific instance.
    """
    if self.isEnabledFor(TRACE):
        self._log(TRACE, msg, args, **kwargs)


if not hasattr(logging.Logger, "trace"):
    logging.Logger.trace = _trace  # type: ignore[attr-defined]
