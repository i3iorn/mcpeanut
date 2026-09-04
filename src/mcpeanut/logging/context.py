from __future__ import annotations

import contextvars
import uuid
from typing import Any


_run_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "mcpeanut_run_id",
    default=uuid.uuid4().hex,
)


def get_run_id() -> str:
    """Return the current application logging run ID."""
    return _run_id.get()


def set_run_id(run_id: str | None = None) -> str:
    """
    Set the current application logging run ID.

    If no ID is supplied, a new UUID is generated.

    The returned ID can be used by callers for result objects,
    diagnostics, or correlation with external systems.
    """
    value = run_id or uuid.uuid4().hex
    _run_id.set(value)
    return value


def reset_run_id(
    token: contextvars.Token[str | None],
) -> None:
    """Restore a previously active run ID."""
    _run_id.reset(token)


class run_context:
    """
    Context manager which associates all logs in a block with
    one run ID.

    Example:

        with run_context() as run_id:
            logger.info("Starting work")
    """

    def __init__(self, run_id: str | None = None) -> None:
        self._run_id = run_id or uuid.uuid4().hex
        self._token: contextvars.Token[str | None] | None = None

    def __enter__(self) -> str:
        self._token = _run_id.set(self._run_id)
        return self._run_id

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        traceback: Any,
    ) -> None:
        if self._token is not None:
            _run_id.reset(self._token)
            self._token = None
