from __future__ import annotations

from typing import Any, Mapping


SENSITIVE_FIELD_NAMES = {
    "access_token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "credentials",
    "password",
    "private_key",
    "refresh_token",
    "secret",
    "session_token",
    "token",
}


SENSITIVE_FIELD_SUFFIXES = (
    "_token",
    "_password",
    "_secret",
    "_api_key",
)


def is_sensitive_key(key: str) -> bool:
    """
    Return True when a field name should be redacted.

    Matching is deliberately conservative to avoid redacting
    unrelated fields which merely contain words such as "token".
    """
    normalized = key.lower().replace("-", "_")

    if normalized in SENSITIVE_FIELD_NAMES:
        return True

    return normalized.endswith(SENSITIVE_FIELD_SUFFIXES)


def redact(
    value: Any,
    *,
    key: str | None = None,
) -> Any:
    """
    Recursively redact sensitive structured values.

    Mappings are copied rather than modified in place.
    Tuples are serialized as lists.
    """
    if key is not None and is_sensitive_key(key):
        return "[REDACTED]"

    if isinstance(value, Mapping):
        return {
            str(item_key): redact(
                item_value,
                key=str(item_key),
            )
            for item_key, item_value in value.items()
        }

    if isinstance(value, list):
        return [redact(item) for item in value]

    if isinstance(value, tuple):
        return [redact(item) for item in value]

    return value
