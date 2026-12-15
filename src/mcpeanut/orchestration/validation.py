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


def validate_call(
    name: str,
    arguments: Any,
    *,
    known_tool_names: set[str],
    input_schema: dict[str, Any] | None,
) -> list[str]:
    """Validate a tool name + arguments against the small JSON-Schema subset.

    Shared by orchestration (ToolCallProposal) and the plain runner loop
    (ToolCall), so both paths enforce identical name/required/extra/type
    rules and produce the same correction feedback.
    """

    errors: list[str] = []

    if name not in known_tool_names:
        errors.append(
            f"Unknown tool '{name}'. "
            f"Available tools: {sorted(known_tool_names)}"
        )
        # No schema to check arguments against if the tool
        # itself doesn't exist.
        return errors

    if not isinstance(arguments, dict):
        errors.append("Tool arguments must be a JSON object.")
        return errors

    errors.extend(
        validate_arguments(
            input_schema or {},
            arguments,
        )
    )

    return errors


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

    return validate_call(
        proposal.name,
        proposal.arguments,
        known_tool_names=known_tool_names,
        input_schema=input_schema,
    )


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

    # Hallucinated / unexpected fields (unless schema explicitly allows any).
    if schema.get("additionalProperties") is not True:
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


_BOOLEAN_TRUE = {"true", "yes", "y", "on", "1"}
_BOOLEAN_FALSE = {"false", "no", "n", "off", "0"}
_NULL_WORDS = {"null", "none", "nil"}


def _schema_types(field_schema: dict[str, Any]) -> list[str]:
    expected = field_schema.get("type")
    if isinstance(expected, list):
        return [str(item) for item in expected if isinstance(item, str)]
    if isinstance(expected, str):
        return [expected]
    return []


def coerce_arguments(
    schema: dict[str, Any],
    arguments: Any,
    *,
    _path: str = "",
    _depth: int = 0,
) -> tuple[Any, list[str]]:
    """Normalize common small-model type drift against a JSON Schema.

    Small local models frequently emit numbers/bools as strings
    ("20", "true"), null as "null", or objects/arrays as JSON-encoded
    strings. Coercing those before validation avoids burning a retry
    on a semantically-correct call. Returns ``(normalized, coercions)``
    where coercions are short human-readable field descriptions for
    logging.
    """

    if _depth > 4 or not isinstance(schema, dict):
        return arguments, []

    if not isinstance(arguments, dict):
        return arguments, []

    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        return arguments, []

    normalized: dict[str, Any] = dict(arguments)
    coercions: list[str] = []

    for field_name, value in arguments.items():
        field_schema = properties.get(field_name)
        if not isinstance(field_schema, dict):
            continue
        new_value, changes = _coerce_value(
            value,
            field_schema,
            path=f"{_path}{field_name}",
            depth=_depth,
        )
        if new_value is not value or changes:
            normalized[field_name] = new_value
            coercions.extend(changes)

    return normalized, coercions


def _coerce_value(
    value: Any,
    field_schema: dict[str, Any],
    *,
    path: str,
    depth: int,
) -> tuple[Any, list[str]]:
    types = _schema_types(field_schema)
    if not types:
        return value, []

    if value is None:
        return None, []

    # Nullable / union types with null.
    if isinstance(value, str) and value.strip().lower() in _NULL_WORDS:
        if "null" in types or field_schema.get("nullable"):
            return None, [f"{path}: string -> null"]

    for expected_type in types:
        if expected_type == "null":
            continue

        # Nested object/array coercion.
        if expected_type == "object" and isinstance(value, dict):
            if isinstance(field_schema.get("properties"), dict):
                nested, changes = coerce_arguments(
                    field_schema, value, _path=f"{path}.", _depth=depth + 1
                )
                return nested, changes
            return value, []
        if expected_type == "array" and isinstance(value, list):
            item_schema = field_schema.get("items")
            if isinstance(item_schema, dict):
                new_items: list[Any] = []
                changes: list[str] = []
                for index, item in enumerate(value):
                    new_item, item_changes = _coerce_value(
                        item,
                        item_schema,
                        path=f"{path}[{index}]",
                        depth=depth + 1,
                    )
                    new_items.append(new_item)
                    changes.extend(item_changes)
                return new_items, changes
            return value, []

        if expected_type == "string":
            if isinstance(value, bool):
                return ("true" if value else "false"), [f"{path}: bool -> string"]
            if isinstance(value, (int, float)):
                return str(value), [f"{path}: number -> string"]
            return value, []

        if expected_type == "integer" and not isinstance(value, bool):
            if isinstance(value, int):
                return value, []
            if isinstance(value, float) and value.is_integer():
                return int(value), [f"{path}: float -> integer"]
            if isinstance(value, str):
                stripped = value.strip()
                try:
                    as_float = float(stripped)
                except ValueError:
                    return value, []
                if as_float.is_integer():
                    return int(as_float), [f"{path}: string -> integer"]
            return value, []

        if expected_type == "number" and not isinstance(value, bool):
            if isinstance(value, (int, float)):
                return value, []
            if isinstance(value, str):
                stripped = value.strip()
                try:
                    as_float = float(stripped)
                except ValueError:
                    return value, []
                if as_float.is_integer() and "." not in stripped and "e" not in stripped.lower():
                    return int(as_float), [f"{path}: string -> number"]
                return as_float, [f"{path}: string -> number"]
            return value, []

        if expected_type == "boolean" and not isinstance(value, bool):
            if isinstance(value, int) and value in (0, 1):
                return bool(value), [f"{path}: integer -> boolean"]
            if isinstance(value, str):
                lowered = value.strip().lower()
                if lowered in _BOOLEAN_TRUE:
                    return True, [f"{path}: string -> boolean"]
                if lowered in _BOOLEAN_FALSE:
                    return False, [f"{path}: string -> boolean"]
            return value, []

        if expected_type in ("object", "array") and isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return value, []
            try:
                import json as _json

                parsed = _json.loads(stripped)
            except (ValueError, TypeError):
                return value, []
            if expected_type == "object" and isinstance(parsed, dict):
                # Re-run nested coercion on the decoded object.
                if isinstance(field_schema.get("properties"), dict):
                    nested, changes = coerce_arguments(
                        field_schema, parsed, _path=f"{path}.", _depth=depth + 1
                    )
                    return nested, [f"{path}: string -> object"] + changes
                return parsed, [f"{path}: string -> object"]
            if expected_type == "array" and isinstance(parsed, list):
                item_schema = field_schema.get("items")
                if isinstance(item_schema, dict):
                    new_items = []
                    changes = [f"{path}: string -> array"]
                    for index, item in enumerate(parsed):
                        new_item, item_changes = _coerce_value(
                            item,
                            item_schema,
                            path=f"{path}[{index}]",
                            depth=depth + 1,
                        )
                        new_items.append(new_item)
                        changes.extend(item_changes)
                    return new_items, changes
                return parsed, [f"{path}: string -> array"]
            return value, []

    return value, []
