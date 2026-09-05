from __future__ import annotations

from typing import Any

from .models import ToolCallProposal

# ============================================================
# Tool-call validation (Part 2.3)
# ============================================================
#
# Validates a tool-matcher proposal against the JSON Schema
# published by the MCP server for that tool (the same
# {"type": "object", "properties": {...}, "required": [...]}
# shape produced by mcp_playground's BaseTool.input_schema()).
# This is a deliberately small JSON-Schema subset — just enough
# to catch the failure modes the plan calls out: unknown tool
# name, missing required fields, wrong types, and hallucinated
# extra fields.
#

_JSON_TYPE_CHECKS: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


def validate_tool_call(
    proposal: ToolCallProposal,
    *,
    known_tool_names: set[str],
    input_schema: dict[str, Any] | None,
) -> list[str]:
    """
    Validate a tool-matcher proposal.

    Returns a list of human-readable error strings; an empty
    list means the proposal is valid.
    """

    errors: list[str] = []

    if proposal.name not in known_tool_names:
        errors.append(
            f"Unknown tool '{proposal.name}'. "
            f"Available tools: {sorted(known_tool_names)}"
        )
        # No schema to check arguments against if the tool
        # itself doesn't exist.
        return errors

    if not isinstance(proposal.arguments, dict):
        errors.append("Tool arguments must be a JSON object.")
        return errors

    errors.extend(
        validate_arguments(
            input_schema or {},
            proposal.arguments,
        )
    )

    return errors


def validate_arguments(
    schema: dict[str, Any],
    arguments: dict[str, Any],
) -> list[str]:
    """Validate arguments against a JSON Schema object subset."""

    errors: list[str] = []

    properties = schema.get("properties", {})

    if not isinstance(properties, dict):
        properties = {}

    required = schema.get("required", [])

    if not isinstance(required, list):
        required = []

    # Missing required fields.
    for field_name in required:

        if field_name not in arguments:
            errors.append(
                f"Missing required argument '{field_name}'."
            )

    # Hallucinated / unexpected fields.
    for field_name in arguments:

        if field_name not in properties:
            errors.append(
                f"Unexpected argument '{field_name}' is not part of "
                "this tool's schema."
            )

    # Type mismatches on fields we do recognize.
    for field_name, value in arguments.items():

        field_schema = properties.get(field_name)

        if not isinstance(field_schema, dict):
            continue

        expected_type = field_schema.get("type")

        if expected_type is None:
            continue

        if field_schema.get("nullable") and value is None:
            continue

        python_type = _JSON_TYPE_CHECKS.get(expected_type)

        if python_type is None:
            # Unknown/unsupported schema type — nothing to check.
            continue

        # bool is a subclass of int in Python; don't let an
        # integer-typed field silently accept True/False.
        if expected_type == "integer" and isinstance(value, bool):
            errors.append(
                f"Argument '{field_name}' must be an integer, got bool."
            )
            continue

        if not isinstance(value, python_type):
            errors.append(
                f"Argument '{field_name}' must be of type "
                f"'{expected_type}', got '{type(value).__name__}'."
            )

    return errors
