"""Schema-valid synthetic tool-call examples with controlled failures.

The generator consumes captured/SFT rows for tool catalogs and prompt
context, generates schema-valid argument objects from each tool's
input_schema, and emits a valid example plus controlled negative
variants for preference/Discriminator training:

  - wrong_tool: a different tool from the catalog (or unknown name)
  - extra_argument: valid call plus an out-of-schema field
  - missing_argument: a required field removed
  - wrong_type: a field replaced with a value of the wrong JSON type
  - malformed_arguments: arguments that are not a JSON object

Deterministic for a given seed. Synthetic rows are clearly marked
with ``"synthetic": true`` and never masquerade as verified captures.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from peanut_tools import ToolDefinition

from .dataset import (
    _parse_tools,
    _prompt_from_row,
    _validate_target,
    load_jsonl_rows,
)

GENERATOR_VERSION = "mcpeanut.finetune.synthetic.v1"


def _types_of(schema: dict[str, Any]) -> list[str]:
    expected = schema.get("type")
    if isinstance(expected, list):
        return [str(item) for item in expected if str(item) != "null"]
    if isinstance(expected, str):
        return [expected]
    if "enum" in schema:
        return ["string"]
    if "properties" in schema:
        return ["object"]
    if "items" in schema:
        return ["array"]
    return ["string"]


def _sample_string(field_name: str, schema: dict[str, Any], rng: random.Random) -> str:
    minimum = schema.get("minLength")
    maximum = schema.get("maxLength")
    lowered = field_name.lower()
    fmt = str(schema.get("format") or "").lower()

    if fmt in {"date", "date-time"}:
        value = "2026-01-01"
    elif fmt == "email":
        value = "user@example.com"
    elif fmt in {"uri", "url"}:
        value = "https://example.com"
    elif any(word in lowered for word in ("path", "file", "filename")):
        value = "sample.txt"
    elif lowered in {"q", "query", "search", "term"}:
        value = "sample query"
    elif lowered.endswith("id") or lowered == "id":
        value = "id-1"
    else:
        value = rng.choice(["sample", "example", "item", "value"])

    if isinstance(maximum, int) and maximum >= 0 and len(value) > maximum:
        value = value[:maximum]
    if isinstance(minimum, int) and len(value) < minimum:
        value = value.ljust(minimum, "x")
    return value


def _generate_value(
    schema: dict[str, Any],
    rng: random.Random,
    *,
    field_name: str = "",
    depth: int = 0,
) -> Any:
    if not isinstance(schema, dict):
        return "sample"
    if depth > 4:
        return "sample"

    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        return copy.deepcopy(rng.choice(schema["enum"]))

    for key in ("anyOf", "oneOf"):
        options = schema.get(key)
        if isinstance(options, list) and options:
            for option in options:
                if isinstance(option, dict):
                    return _generate_value(
                        option, rng, field_name=field_name, depth=depth + 1
                    )

    expected = _types_of(schema)[0]

    if expected == "object":
        properties = schema.get("properties")
        if not isinstance(properties, dict) or not properties:
            return {}
        required = schema.get("required")
        if isinstance(required, list) and required:
            fields = [name for name in required if name in properties]
        else:
            fields = list(properties.keys())
        return {
            name: _generate_value(
                properties[name],
                rng,
                field_name=str(name),
                depth=depth + 1,
            )
            for name in fields
            if isinstance(properties[name], dict)
        }

    if expected == "array":
        items_schema = schema.get("items")
        if not isinstance(items_schema, dict):
            items_schema = {"type": "string"}
        minimum = schema.get("minItems")
        count = minimum if isinstance(minimum, int) and minimum > 0 else 1
        maximum = schema.get("maxItems")
        if isinstance(maximum, int) and maximum >= 0:
            count = min(count, maximum)
        count = min(count, 4)
        return [
            _generate_value(
                items_schema,
                rng,
                field_name=field_name,
                depth=depth + 1,
            )
            for _ in range(count)
        ]

    if expected == "integer":
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        low = int(minimum) if isinstance(minimum, (int, float)) else 1
        high = int(maximum) if isinstance(maximum, (int, float)) else low + 9
        if high < low:
            low, high = high, low
        return rng.randint(low, high)

    if expected == "number":
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        low = float(minimum) if isinstance(minimum, (int, float)) else 0.0
        high = float(maximum) if isinstance(maximum, (int, float)) else low + 10.0
        if high < low:
            low, high = high, low
        return round(rng.uniform(low, high), 2)

    if expected == "boolean":
        return rng.choice([True, False])

    if expected == "null":
        return None

    return _sample_string(field_name, schema, rng)


def _generate_arguments(tool: ToolDefinition, rng: random.Random) -> dict[str, Any]:
    schema = tool.input_schema or {"type": "object", "properties": {}}
    value = _generate_value(schema, rng, field_name="", depth=0)
    if isinstance(value, dict):
        return value
    return {}


def _wrong_value_for(field_schema: dict[str, Any]) -> Any:
    expected = _types_of(field_schema)[0]
    if expected in {"integer", "number"}:
        return "not-a-number"
    if expected == "boolean":
        return "maybe"
    if expected == "string":
        return 12345
    if expected == "array":
        return "not-an-array"
    if expected == "object":
        return "not-an-object"
    return ["wrong-type"]


def _call_message(call: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(
                        call.get("arguments"), ensure_ascii=False
                    ),
                },
            }
        ],
    }


def _make_record(
    *,
    kind: str,
    prompt: str,
    tools: list[ToolDefinition],
    call: dict[str, Any],
    rng: random.Random,
    seed: int,
    index: int,
    chosen: dict[str, Any] | None = None,
) -> dict[str, Any]:
    validation_errors = _validate_target(call, tools)
    schema_valid = not validation_errors
    return {
        "schema_version": 2,
        "record_type": "synthetic_example",
        "synthetic": True,
        "generator": GENERATOR_VERSION,
        "seed": seed,
        "index": index,
        "kind": kind,
        "step": f"synthetic role: {kind} ({call.get('name', '')})",
        "attempt": 1,
        "prompt": prompt,
        "tools": [tool.to_dict() for tool in tools],
        "messages": [
            {"role": "user", "content": prompt},
            _call_message(call),
        ],
        "target": call,
        "chosen": chosen if chosen is not None else (call if kind == "valid" else None),
        "rejected": call if kind != "valid" else None,
        "validation_errors": validation_errors,
        "schema_valid": schema_valid,
        "should_accept": kind == "valid",
        "synthetic_token": hashlib.sha256(
            f"{seed}:{index}:{kind}:{rng.random()}".encode("utf-8")
        ).hexdigest()[:16],
    }


def _controlled_failures(
    valid_call: dict[str, Any],
    tool: ToolDefinition,
    tools: list[ToolDefinition],
    rng: random.Random,
) -> list[tuple[str, dict[str, Any]]]:
    outputs: list[tuple[str, dict[str, Any]]] = []
    schema = tool.input_schema or {}
    properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    args = valid_call["arguments"] if isinstance(valid_call["arguments"], dict) else {}

    # 1. wrong tool
    others = [item for item in tools if item.name != tool.name]
    if others:
        other = others[0]
        outputs.append(
            (
                "wrong_tool",
                {
                    "name": other.name,
                    "arguments": _generate_arguments(other, rng),
                },
            )
        )
    else:
        outputs.append(
            (
                "wrong_tool",
                {
                    "name": f"{tool.name}_other_tool",
                    "arguments": copy.deepcopy(args),
                },
            )
        )

    # 2. extra argument
    extra_args = copy.deepcopy(args)
    extra_name = "__unexpected_field__"
    while extra_name in extra_args:
        extra_name += "_x"
    extra_args[extra_name] = "not-in-schema"
    outputs.append(("extra_argument", {"name": tool.name, "arguments": extra_args}))

    # 3. missing required argument
    required = schema.get("required")
    if isinstance(required, list) and required:
        missing_args = copy.deepcopy(args)
        removed = False
        for name in required:
            if name in missing_args:
                missing_args.pop(name)
                removed = True
                break
        if removed:
            outputs.append(
                ("missing_argument", {"name": tool.name, "arguments": missing_args})
            )

    # 4. wrong value type
    for field_name, field_schema in properties.items():
        if not isinstance(field_schema, dict):
            continue
        if field_name not in args:
            continue
        wrong_args = copy.deepcopy(args)
        wrong_args[field_name] = _wrong_value_for(field_schema)
        outputs.append(("wrong_type", {"name": tool.name, "arguments": wrong_args}))
        break

    # 5. malformed arguments (not a JSON object)
    outputs.append(
        (
            "malformed_arguments",
            {"name": tool.name, "arguments": "not-a-json-object"},
        )
    )
    return outputs


def generate_synthetic_dataset(
    input_path: str | Path,
    out_path: str | Path,
    *,
    count: int = 10,
    seed: int = 0,
) -> dict[str, Any]:
    """Generate synthetic valid and controlled-failure examples.

    ``count`` is the number of base synthetic tasks; each produces one
    valid example plus its applicable controlled failures.
    """

    if count <= 0:
        raise ValueError("count must be greater than zero.")

    input_path = Path(input_path)
    out_path = Path(out_path)
    rows, load_skipped = load_jsonl_rows(input_path)

    seeds: list[tuple[str, list[ToolDefinition]]] = []
    for row in rows:
        tools = _parse_tools(row.get("tools"))
        if not tools:
            continue
        prompt = _prompt_from_row(row) or str(row.get("step") or "")
        if not prompt.strip():
            continue
        if row.get("record_type") == "synthetic_example":
            continue
        seeds.append((prompt, tools))

    if not seeds:
        raise ValueError(
            f"No usable seed rows with tools/prompt found in {input_path}."
        )

    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    by_kind: Counter[str] = Counter()

    for index in range(count):
        base_prompt, tools = seeds[index % len(seeds)]
        tool = rng.choice(tools)
        args = _generate_arguments(tool, rng)
        valid_call = {"name": tool.name, "arguments": args}
        description = " ".join(str(tool.description).split())[:120]
        prompt = (
            f"{base_prompt}\nUse the {tool.name} tool"
            + (f" ({description})" if description else "")
            + f" with argument values: {json.dumps(args, sort_keys=True, ensure_ascii=False)}"
        )

        valid_record = _make_record(
            kind="valid",
            prompt=prompt,
            tools=tools,
            call=valid_call,
            rng=rng,
            seed=seed,
            index=index,
        )
        records.append(valid_record)
        by_kind["valid"] += 1

        for kind, call in _controlled_failures(
            valid_call, tool, tools, rng
        ):
            records.append(
                _make_record(
                    kind=kind,
                    prompt=prompt,
                    tools=tools,
                    call=call,
                    rng=rng,
                    seed=seed,
                    index=index,
                    chosen=valid_call,
                )
            )
            by_kind[kind] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            )
            handle.write("\n")

    summary = {
        "generator": GENERATOR_VERSION,
        "input": str(input_path),
        "out": str(out_path),
        "seed": seed,
        "requested_base_examples": count,
        "seed_rows_used": len(seeds),
        "output_records": len(records),
        "by_kind": dict(by_kind),
        "schema_valid_by_kind": dict(
            Counter(
                record["kind"]
                for record in records
                if record["schema_valid"]
            )
        ),
        "load_skipped": len(load_skipped),
    }
    (out_path.parent / f"{out_path.name}.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
