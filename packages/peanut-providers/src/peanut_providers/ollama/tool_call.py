from __future__ import annotations

import json
import uuid
from typing import Any

from peanut_core.messages import NeutralToolCall
from .logging import ollama_logger

_logger = ollama_logger.getChild("tool_call")


def mint_call_id(index: int) -> str:
    """Invent an id for a tool call that arrived without one.

    Ollama does not send tool-call ids, but the neutral message
    model requires them so that a result can be matched to the
    call it answers. Minting happens here, in the adapter,
    rather than in the runner: an id the provider never saw is a
    provider detail, and provider details do not belong in
    provider-neutral code.

    The index keeps ids readable when a single turn requests
    several tools; the random suffix keeps them distinct across
    turns.
    """

    return f"call_{index}_{uuid.uuid4().hex[:8]}"


def _validate_dict(value: Any) -> None:
    if not isinstance(value, dict):
        _logger.error(
            "Malformed tool call: not a dict.",
            extra={
                "event": "ollama_tool_call_malformed",
                "raw_value_preview": str(value)[:200],
            },
        )
        raise ValueError("Ollama returned a malformed tool call.")


def _validate_function_dict(function: Any) -> None:
    if not isinstance(function, dict):
        _logger.error(
            "Malformed tool call: missing 'function' object.",
            extra={
                "event": "ollama_tool_call_missing_function",
                "raw_value_preview": str(function)[:200] if function is not None else "None",
            },
        )
        raise ValueError("Ollama returned a malformed tool call.")


def _extract_name(function: dict) -> str:
    name = function.get("name")
    if not isinstance(name, str) or not name.strip():
        _logger.error(
            "Tool call missing valid name.",
            extra={
                "event": "ollama_tool_call_missing_name",
                "raw_function_preview": str(function)[:200],
            },
        )
        raise ValueError(
            "Ollama returned a tool call without a valid tool name."
        )
    return name.strip()


def parse_tool_call(
    value: Any,
    *,
    call_id: str,
) -> NeutralToolCall:
    """Parse one Ollama tool call into the neutral shape."""

    _logger.debug(
        "Parsing tool call from Ollama.",
        extra={
            "event": "ollama_tool_call_parse_start",
            "raw_value_preview": str(value)[:200],
        },
    )

    _validate_dict(value)
    function = value.get("function")
    _validate_function_dict(function)

    # ------------------------------------------------------------
    # Name
    # ------------------------------------------------------------
    name = _extract_name(function)
    name = name.strip()

    # ------------------------------------------------------------
    # Arguments
    # ------------------------------------------------------------
    arguments = function.get("arguments", {})

    if arguments is None:
        arguments = {}

    # Some models emit the argument object as a JSON string.
    if isinstance(arguments, str):

        try:
            arguments = json.loads(arguments)

        except json.JSONDecodeError as exc:
            _logger.error(
                "Invalid JSON in tool call arguments.",
                extra={
                    "event": "ollama_tool_call_invalid_json",
                    "arguments_preview": arguments[:200],
                    "error": str(exc),
                },
            )
            raise ValueError(
                "Ollama returned invalid JSON for tool arguments."
            ) from exc

    if not isinstance(arguments, dict):
        _logger.error(
            "Tool call arguments are not a dict.",
            extra={
                "event": "ollama_tool_call_invalid_arguments_type",
                "arguments_preview": str(arguments)[:200],
            },
        )
        raise ValueError(
            "Ollama returned tool arguments that are not an object."
        )

    _logger.debug(
        "Tool call parsed successfully.",
        extra={
            "event": "ollama_tool_call_parsed",
            "tool_name": name,
            "tool_call_id": call_id,
            "argument_keys": list(arguments.keys()),
        },
    )

    return NeutralToolCall(
        id=call_id,
        name=name,
        arguments=arguments,
    )


def render_tool_call(call: NeutralToolCall) -> dict[str, Any]:
    """Render a neutral tool call back into Ollama's wire shape.

    The id is deliberately dropped: Ollama has no field for it
    and would reject or ignore the extra key.
    """

    return {
        "function": {
            "name": call.name,
            "arguments": call.arguments,
        }
    }


__all__ = [
    "mint_call_id",
    "parse_tool_call",
    "render_tool_call",
]
