"""Dataset export utilities for fine-tuning tool-matcher models.

Consumes the JSONL capture emitted by ToolMatcherTrainingWriter and
produces:

  - sft_train.jsonl / sft_eval.jsonl: verified, schema-valid,
    deduplicated SFT examples split by run/session/time group
  - preferences.jsonl: chosen-vs-rejected pairs mined from failed
    attempts of the same run/step
  - summary.json: counts, skipped reasons, exclusions, coverage
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from peanut_tools import ToolDefinition
from mcpeanut.orchestration.example_writer import canonical_json
from mcpeanut.orchestration.models import ToolCallProposal
from mcpeanut.orchestration.validation import validate_tool_call


def _normalize_text(text: str) -> str:
    return " ".join(str(text).split()).lower()


def _call_from_messages(messages: Any) -> dict[str, Any] | None:
    if not isinstance(messages, list):
        return None
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            continue
        first = tool_calls[0]
        if not isinstance(first, dict):
            continue
        function = first.get("function") or {}
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        raw_args = function.get("arguments", {})
        if not isinstance(name, str) or not name:
            continue
        if isinstance(raw_args, str):
            try:
                arguments = json.loads(raw_args or "{}")
            except (json.JSONDecodeError, TypeError):
                arguments = raw_args
        else:
            arguments = raw_args
        return {"name": name, "arguments": arguments}
    return None


def _prompt_from_row(row: dict[str, Any]) -> str:
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if (
                isinstance(message, dict)
                and message.get("role") == "user"
                and isinstance(message.get("content"), str)
                and message["content"].strip()
            ):
                return message["content"]
    return ""


def _target_call_from_row(row: dict[str, Any]) -> dict[str, Any] | None:
    for key in ("executed_call", "parsed_call", "raw_call", "response"):
        value = row.get(key)
        if isinstance(value, dict) and isinstance(value.get("name"), str):
            return {"name": value["name"], "arguments": value.get("arguments")}
    return _call_from_messages(row.get("messages"))


def _rejected_call_from_row(row: dict[str, Any]) -> dict[str, Any] | None:
    for key in ("parsed_call", "raw_call", "response"):
        value = row.get(key)
        if isinstance(value, dict) and isinstance(value.get("name"), str):
            return {"name": value["name"], "arguments": value.get("arguments")}
    return _call_from_messages(row.get("messages"))


def row_hashes(row: dict[str, Any]) -> tuple[str, str]:
    """Return ``(case_hash, prompt_tools_hash)`` for exclusion/reporting.

    case_hash covers normalized prompt + tool catalog + expected call.
    prompt_tools_hash covers prompt + catalog only (so an eval prompt
    cannot leak through a different failed call attempt).
    """

    prompt = _normalize_text(_prompt_from_row(row))
    tools = row.get("tools") if isinstance(row.get("tools"), list) else []
    call = _target_call_from_row(row)
    tools_canon = canonical_json(tools)
    prompt_payload = canonical_json(
        {"prompt": prompt, "tools": json.loads(tools_canon)}
    )
    prompt_tools_hash = hashlib.sha256(
        prompt_payload.encode("utf-8")
    ).hexdigest()
    case_payload = canonical_json(
        {
            "prompt": prompt,
            "tools": json.loads(tools_canon),
            "call": call,
        }
    )
    case_hash = hashlib.sha256(case_payload.encode("utf-8")).hexdigest()
    return case_hash, prompt_tools_hash


def load_jsonl_rows(
    path: str | Path,
) -> tuple[list[dict[str, Any]], list[tuple[int, str]]]:
    """Read JSONL rows; malformed lines are skipped and reported."""

    file_path = Path(path)
    rows: list[dict[str, Any]] = []
    skipped: list[tuple[int, str]] = []
    try:
        raw = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Unable to read {file_path}: {exc}") from exc

    for line_number, line in enumerate(raw.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            skipped.append((line_number, f"invalid JSON: {exc}"))
            continue
        if not isinstance(value, dict):
            skipped.append((line_number, "row is not a JSON object"))
            continue
        if value.get("record_type") == "run_outcome":
            continue
        rows.append(value)
    return rows, skipped


def load_outcomes(path: str | Path) -> dict[str, dict[str, Any]]:
    outcome_path = Path(path)
    if not outcome_path.exists():
        return {}
    outcomes: dict[str, dict[str, Any]] = {}
    try:
        raw = outcome_path.read_text(encoding="utf-8")
    except OSError:
        return {}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(entry, dict):
            continue
        run_id = entry.get("run_id")
        if isinstance(run_id, str) and run_id:
            outcomes[run_id] = entry
    return outcomes


def default_outcomes_path(input_path: str | Path) -> Path:
    return Path(f"{Path(input_path)}.outcomes.jsonl")


def _validate_target(
    target: dict[str, Any] | None,
    tools: list[ToolDefinition],
) -> list[str]:
    if target is None:
        return ["no tool call"]
    name = target.get("name")
    arguments = target.get("arguments")
    if not isinstance(name, str) or not name:
        return ["tool call has no name"]
    proposal = ToolCallProposal(
        name=name,
        arguments=arguments,  # type: ignore[arg-type]
    )
    tool = next((item for item in tools if item.name == name), None)
    return validate_tool_call(
        proposal,
        known_tool_names={item.name for item in tools},
        input_schema=tool.input_schema if tool else None,
    )


def _parse_tools(raw_tools: Any) -> list[ToolDefinition]:
    if not isinstance(raw_tools, list):
        return []
    tools: list[ToolDefinition] = []
    for entry in raw_tools:
        try:
            tools.append(ToolDefinition.from_dict(entry))
        except (ValueError, TypeError):
            continue
    return tools


def _tool_call_message(call: dict[str, Any]) -> dict[str, Any]:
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


def _tokens(text: str) -> set[str]:
    import re

    return set(re.findall(r"[a-z0-9_]{2,}", text.lower()))


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _run_key(row: dict[str, Any], index: int) -> str:
    run_id = row.get("run_id")
    if isinstance(run_id, str) and run_id:
        return f"run:{run_id}"
    session_id = row.get("session_id")
    if isinstance(session_id, str) and session_id:
        return f"session:{session_id}"
    timestamp = row.get("timestamp")
    if isinstance(timestamp, str) and len(timestamp) >= 10:
        return f"time:{timestamp[:10]}"
    return f"legacy:{index}"


def _split_groups(
    group_keys: list[str],
    *,
    eval_fraction: float,
    seed: int,
) -> set[str]:
    unique = sorted(set(group_keys))
    if not unique or eval_fraction <= 0:
        return set()
    ordered = sorted(
        unique,
        key=lambda key: hashlib.sha256(
            f"{seed}:{key}".encode("utf-8")
        ).hexdigest(),
    )
    if eval_fraction >= 1.0:
        return set(ordered)
    count = max(1, int(round(len(ordered) * eval_fraction)))
    count = min(count, len(ordered) - 1) if len(ordered) > 1 else 0
    return set(ordered[:count])


def export_dataset(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    exclude_eval_paths: list[str | Path] | tuple[str | Path, ...] = (),
    outcomes_path: str | Path | None = None,
    eval_fraction: float = 0.1,
    seed: int = 0,
    near_dup_threshold: float = 0.92,
    require_task_outcome: bool = True,
    allow_unverified: bool = False,
) -> dict[str, Any]:
    """Build SFT/preference datasets and a coverage report.

    Only rows that are verified positives (validation passed, execution
    succeeded, step succeeded, and the run task outcome succeeded when
    required) enter SFT sets. Failed attempts stay available as
    preference negatives rather than being discarded.
    """

    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, load_skipped = load_jsonl_rows(input_path)
    if outcomes_path is None:
        outcomes_path = default_outcomes_path(input_path)
    outcomes = load_outcomes(outcomes_path)

    excluded_case_hashes: set[str] = set()
    excluded_prompt_hashes: set[str] = set()
    excluded_rows = 0
    for exclude_path in exclude_eval_paths:
        eval_rows, _ = load_jsonl_rows(exclude_path)
        for eval_row in eval_rows:
            try:
                case_hash, prompt_hash = row_hashes(eval_row)
            except Exception:
                continue
            excluded_case_hashes.add(case_hash)
            excluded_prompt_hashes.add(prompt_hash)
            excluded_rows += 1

    skipped_reasons: Counter[str] = Counter()
    outcome_counts: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    task_outcome_counts: Counter[str] = Counter()

    candidates: list[dict[str, Any]] = []
    attempts_by_group: dict[tuple[str, str, str], list[dict[str, Any]]] = (
        defaultdict(list)
    )
    seen_exact: set[str] = set()
    kept_signatures: dict[str, list[set[str]]] = defaultdict(list)
    duplicates_exact = 0
    duplicates_near = 0
    excluded_count = 0

    for index, row in enumerate(rows):
        record_type = row.get("record_type")
        if record_type and record_type != "tool_matcher_attempt":
            skipped_reasons["unsupported_record_type"] += 1
            continue

        prompt = _prompt_from_row(row)
        if not prompt.strip():
            skipped_reasons["missing_prompt"] += 1
            continue

        tools = _parse_tools(row.get("tools"))
        if not tools:
            skipped_reasons["missing_tools"] += 1
            continue

        target = _target_call_from_row(row)
        outcome = str(row.get("outcome") or "unknown")
        outcome_counts[outcome] += 1

        run_id = str(row.get("run_id") or "")
        run_outcome = outcomes.get(run_id) if run_id else None
        if run_outcome is not None:
            task_ok = bool(run_outcome.get("success")) and not bool(
                run_outcome.get("stopped")
            )
            task_label = "succeeded" if task_ok else "failed"
        elif row.get("task_outcome") == "succeeded":
            task_ok = True
            task_label = "succeeded"
        else:
            task_ok = False
            task_label = "missing"
        task_outcome_counts[task_label] += 1

        validation_errors = _validate_target(target, tools)
        raw_call = row.get("parsed_call") or row.get("raw_call")
        coerced = bool(row.get("coercions")) or (
            isinstance(raw_call, dict)
            and isinstance(target, dict)
            and raw_call.get("name") == target.get("name")
            and raw_call.get("arguments") != target.get("arguments")
        )

        case_hash, prompt_tools_hash = row_hashes(row)
        if (
            case_hash in excluded_case_hashes
            or prompt_tools_hash in excluded_prompt_hashes
        ):
            excluded_count += 1
            skipped_reasons["excluded_frozen_eval"] += 1
            continue

        group = _run_key(row, index)
        step_id = str(row.get("step_id") or row.get("step") or row.get("step_id") or "")
        attempt_record = {
            "row": row,
            "prompt": prompt,
            "tools": tools,
            "tools_raw": row.get("tools"),
            "target": target,
            "raw_call": raw_call,
            "outcome": outcome,
            "validation_errors": validation_errors,
            "coerced": coerced,
            "run_id": run_id,
            "step_id": step_id,
            "group": group,
            "task_ok": task_ok,
            "task_label": task_label,
            "case_hash": case_hash,
            "prompt_tools_hash": prompt_tools_hash,
            "attempt": row.get("attempt", 1),
            "timestamp": row.get("timestamp", ""),
            "verified_positive": bool(row.get("verified_positive")),
            "step_success": bool(row.get("step_success")),
        }
        attempts_by_group[(run_id, step_id, prompt_tools_hash)].append(
            attempt_record
        )

        task_verified = task_ok or (
            allow_unverified and task_label != "failed"
        ) or (not require_task_outcome and task_label != "failed")
        verified = (
            attempt_record["verified_positive"]
            and attempt_record["step_success"]
            and not validation_errors
            and task_verified
        )
        attempt_record["verified"] = verified
        if not verified:
            if not attempt_record["verified_positive"]:
                skipped_reasons["negative_or_failed_attempt"] += 1
            elif attempt_record["verified_positive"] and validation_errors:
                skipped_reasons["schema_invalid"] += 1
            elif attempt_record["verified_positive"] and not task_ok:
                skipped_reasons["task_outcome_not_verified"] += 1
            else:
                skipped_reasons["unverified"] += 1
            continue

        if target is None:
            skipped_reasons["no_tool_call"] += 1
            continue
        if not isinstance(target.get("arguments"), dict):
            skipped_reasons["schema_invalid"] += 1
            continue

        canonical_call = {
            "name": target["name"],
            "arguments": target["arguments"],
        }
        exact_key = hashlib.sha256(
            canonical_json(
                {
                    "prompt": _normalize_text(prompt),
                    "tools": row.get("tools"),
                    "call": canonical_call,
                }
            ).encode("utf-8")
        ).hexdigest()
        if exact_key in seen_exact:
            duplicates_exact += 1
            skipped_reasons["duplicate_exact"] += 1
            continue

        signature_text = (
            f"{prompt} {canonical_call['name']} "
            f"{canonical_json(canonical_call['arguments'])}"
        )
        signature = _tokens(signature_text)
        near_bucket = canonical_call["name"]
        is_near = any(
            _jaccard(signature, prior) >= near_dup_threshold
            for prior in kept_signatures[near_bucket]
        )
        if is_near:
            duplicates_near += 1
            skipped_reasons["duplicate_near"] += 1
            continue

        seen_exact.add(exact_key)
        kept_signatures[near_bucket].append(signature)
        tool_counts[canonical_call["name"]] += 1
        candidates.append(
            {
                **attempt_record,
                "exact_key": exact_key,
            }
        )

    # Split by whole groups (run/session/time), never rows.
    eval_groups = _split_groups(
        [item["group"] for item in candidates],
        eval_fraction=eval_fraction,
        seed=seed,
    )

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for item in candidates:
        split = "eval" if item["group"] in eval_groups else "train"
        row = item["row"]
        target = item["target"]
        sft_row = {
            "schema_version": 2,
            "record_type": "sft_example",
            "step": row.get("step", ""),
            "attempt": item["attempt"],
            "tools": item["tools_raw"],
            "messages": [
                {"role": "user", "content": item["prompt"]},
                _tool_call_message(target),
            ],
            "prompt": item["prompt"],
            "target": target,
            "verified": True,
            "split": split,
            "run_id": item["run_id"],
            "step_id": item["step_id"],
            "task_outcome": "succeeded",
            "coerced": item["coerced"],
            "case_hash": item["case_hash"],
            "prompt_tools_hash": item["prompt_tools_hash"],
            "tools_fingerprint": row.get("tools_fingerprint", ""),
            "timestamp": item["timestamp"],
            "source": {
                "outcome": item["outcome"],
                "attempt": item["attempt"],
                "provider": row.get("provider", ""),
                "model": row.get("model", ""),
                "provider_config": row.get("provider_config", {}),
                "tool_schema_hashes": row.get("tool_schema_hashes", {}),
            },
        }
        if split == "eval":
            eval_rows.append(sft_row)
        else:
            train_rows.append(sft_row)

    # Mine preference pairs from each run/step group's failed attempts.
    preference_pairs: list[dict[str, Any]] = []
    groups_with_chosen = 0
    groups_without_chosen = 0
    seen_pairs: set[str] = set()
    rejected_without_call = 0

    for (_run_id, _step_id, _hash), group_attempts in attempts_by_group.items():
        chosen_items = [
            item
            for item in group_attempts
            if item["verified"]
            and item["target"] is not None
            and isinstance(item["target"].get("arguments"), dict)
        ]
        if not chosen_items:
            groups_without_chosen += 1
            continue
        groups_with_chosen += 1
        chosen = chosen_items[0]
        chosen_call = chosen["target"]
        for rejected in group_attempts:
            if rejected is chosen:
                continue
            if rejected["verified_positive"] and rejected["step_success"]:
                continue
            if rejected["outcome"] not in {
                "validation_failed",
                "execution_failed",
                "no_tool_call",
                "request_failed",
            }:
                continue
            rejected_call = _rejected_call_from_row(rejected["row"])
            if rejected_call is None:
                rejected_without_call += 1
                continue
            if canonical_json(rejected_call) == canonical_json(chosen_call):
                continue
            pair_key = hashlib.sha256(
                canonical_json(
                    {
                        "prompt": _normalize_text(chosen["prompt"]),
                        "tools": chosen["tools_raw"],
                        "chosen": chosen_call,
                        "rejected": rejected_call,
                    }
                ).encode("utf-8")
            ).hexdigest()
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            preference_pairs.append(
                {
                    "schema_version": 2,
                    "record_type": "preference_pair",
                    "run_id": chosen["run_id"],
                    "step_id": chosen["step_id"],
                    "prompt": chosen["prompt"],
                    "tools": chosen["tools_raw"],
                    "messages": [{"role": "user", "content": chosen["prompt"]}],
                    "chosen": chosen_call,
                    "rejected": rejected_call,
                    "rejection_reason": rejected["outcome"],
                    "rejected_validation_errors": rejected[
                        "validation_errors"
                    ],
                    "chosen_attempt": chosen["attempt"],
                    "rejected_attempt": rejected["attempt"],
                    "case_hash": chosen["case_hash"],
                    "prompt_tools_hash": chosen["prompt_tools_hash"],
                    "timestamp": chosen["timestamp"],
                }
            )

    def write_jsonl(path: Path, entries: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(
                    json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
                )
                handle.write("\n")

    write_jsonl(out_dir / "sft_train.jsonl", train_rows)
    write_jsonl(out_dir / "sft_eval.jsonl", eval_rows)
    write_jsonl(out_dir / "preferences.jsonl", preference_pairs)

    summary = {
        "schema_version": 2,
        "input": str(input_path),
        "out_dir": str(out_dir),
        "attempts_total": len(rows),
        "attempt_load_skipped": [
            {"line": line, "reason": reason}
            for line, reason in load_skipped
        ],
        "sft_train": len(train_rows),
        "sft_eval": len(eval_rows),
        "sft_total": len(train_rows) + len(eval_rows),
        "preference_pairs": len(preference_pairs),
        "preference_groups_with_chosen": groups_with_chosen,
        "preference_groups_without_chosen": groups_without_chosen,
        "rejected_attempts_without_call": rejected_without_call,
        "duplicates_removed": {
            "exact": duplicates_exact,
            "near": duplicates_near,
            "total": duplicates_exact + duplicates_near,
        },
        "excluded_frozen_eval": excluded_count,
        "frozen_eval_rows_indexed": excluded_rows,
        "skipped": dict(skipped_reasons),
        "outcomes": dict(outcome_counts),
        "task_outcomes": dict(task_outcome_counts),
        "tools": dict(tool_counts),
        "splits": {
            "eval_groups": sorted(eval_groups),
            "train_groups": sorted(
                {
                    item["group"]
                    for item in candidates
                    if item["group"] not in eval_groups
                }
            ),
            "eval_fraction": eval_fraction,
            "seed": seed,
        },
        "near_dup_threshold": near_dup_threshold,
        "require_task_outcome": require_task_outcome,
        "allow_unverified": allow_unverified,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
