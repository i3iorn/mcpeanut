from .context import (
    get_run_id,
    reset_run_id,
    run_context,
    set_run_id,
)
from .access import get_logger

# Import for its side effect: registers the TRACE level and
# patches logging.Logger.trace() onto the stdlib class. Every
# module in the project reaches this package before it can call
# get_logger(), so importing it here — rather than requiring each
# call site to import `levels` itself — is what guarantees
# `.trace()` exists on every logger by the time anything logs.
from .levels import TRACE


__all__ = [
    "TRACE",
    "get_logger",
    "get_run_id",
    "reset_run_id",
    "run_context",
    "set_run_id",
]


# `configure_app_logging` is re-exported lazily (PEP 562) rather
# than imported eagerly. The configure module imports this package's
# sibling `config` at import time, and `config` in turn imports this
# package to reach get_logger — an eager import here would deadlock
# that cycle during package import. Resolving the name only when it
# is actually looked up leaves both import graphs intact.
def __getattr__(name: str):
    if name == "configure_app_logging":
        from .configure import configure_app_logging

        return configure_app_logging
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
