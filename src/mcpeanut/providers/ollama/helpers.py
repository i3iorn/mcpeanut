from __future__ import annotations

from typing import Any

from mcpeanut.logging import get_logger

_logger = get_logger("runner.ollama")


def _extract_message(
    response: Any,
) -> dict[str, Any]:
    """Extract the message payload from an Ollama response."""

    try:

        message = response.message

    except AttributeError as exc:

        raise RuntimeError(
            "Ollama response does not contain a message."
        ) from exc

    return _to_dict(
        message
    )


def _to_dict(
    value: Any,
) -> dict[str, Any]:
    """Convert an Ollama SDK object to a dictionary."""

    if hasattr(
        value,
        "model_dump",
    ):

        value = value.model_dump(
            exclude_none=True
        )

    if isinstance(
        value,
        dict,
    ):
        return value

    return {}


def _get_dict(
    value: dict[str, Any],
    key: str,
) -> dict[str, Any]:

    result = value.get(
        key,
        {},
    )

    if isinstance(
        result,
        dict,
    ):
        return result

    return {}


def _get_str(
    value: dict[str, Any],
    key: str,
) -> str | None:

    result = value.get(
        key
    )

    if isinstance(
        result,
        str,
    ):
        return result

    return None


def _get_int(
    value: dict[str, Any],
    key: str,
) -> int | None:

    result = value.get(
        key
    )

    if isinstance(
        result,
        int,
    ):
        return result

    return None
