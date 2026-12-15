"""Shared retry/no-progress policy helpers for both loop types."""

from __future__ import annotations

from collections.abc import Sequence

REPEATED_ERROR_LIMIT = 2


def has_repeated_error(
    errors: Sequence[str | None],
    *,
    limit: int = REPEATED_ERROR_LIMIT,
) -> bool:
    """Return True when the last ``limit`` errors are identical and non-empty."""

    if limit < 2 or len(errors) < limit:
        return False
    recent = errors[-limit:]
    first = recent[0]
    return bool(first) and all(error == first for error in recent[1:])
