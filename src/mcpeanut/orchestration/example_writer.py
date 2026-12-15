from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from peanut_core.messages import ConversationMessage, NeutralToolCall
from peanut_tools import ToolDefinition
from peanut_logging import get_logger, get_run_id
from .models import PlanStep

_logger = get_logger("orchestration.example_writer")

CAPTURE_SCHEMA_VERSION = 2


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def tool_schema_fingerprints(
    tools: Sequence[ToolDefinition],
) -> tuple[str, dict[str, str]]:
    """Return ``(tools_fingerprint, per_tool_schema_hashes)``.

    The overall fingerprint covers names/descriptions/schemas so a
    dataset can detect when the tool catalog changed between capture
    and training. The per-tool hashes cover just the input schema,
    which is what argument validation depends on.
    """

    schema_hashes: dict[str, str] = {}
    for tool in tools:
        payload = canonical_json(tool.input_schema or {}).encode("utf-8")
        schema_hashes[tool.name] = hashlib.sha256(payload).hexdigest()

    tools_payload = canonical_json([tool.to_dict() for tool in tools]).encode(
        "utf-8"
    )
    return hashlib.sha256(tools_payload).hexdigest(), schema_hashes


def _serialize_message(message: ConversationMessage) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "role": message.get("role", ""),
        "content": message.get("content", ""),
    }
    tool_calls = message.get("tool_calls") or ()
    if tool_calls:
        serialized_calls = []
        for call in tool_calls:
            if isinstance(call, NeutralToolCall):
                serialized_calls.append(
                    {
                        "id": call.id,
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                )
            elif isinstance(call, dict):
                serialized_calls.append(dict(call))
        if serialized_calls:
            payload["tool_calls"] = serialized_calls
    if message.get("tool_call_id"):
        payload["tool_call_id"] = message["tool_call_id"]
    if message.get("name"):
        payload["name"] = message["name"]
    return payload


def _call_payload(
    call: Any,
) -> dict[str, Any] | None:
    if call is None:
        return None
    if isinstance(call, NeutralToolCall):
        return {"name": call.name, "arguments": call.arguments}
    if isinstance(call, dict):
        name = call.get("name")
        arguments = call.get("arguments")
        if isinstance(name, str):
            return {"name": name, "arguments": arguments}
        return None
    name = getattr(call, "name", None)
    arguments = getattr(call, "arguments", None)
    if isinstance(name, str):
        return {"name": name, "arguments": arguments}
    return None


class ToolMatcherTrainingWriter:
    """Append-only JSONL capture of every tool-matcher attempt.

    Each row keeps the original eval-compatible fields (`step`,
    `attempt`, `tools`, `messages`) and adds provenance and outcome
    fields needed for fine-tuning:

      - run/step/attempt identity and timestamp
      - provider/model/config snapshot
      - tool catalog fingerprint and per-tool schema hashes
      - prompt + full conversation snapshot + raw model output
      - parsed call (what the model emitted) and executed call
        (after argument coercion)
      - validation errors, coercion notes, execution result/error,
        outcome classification, step success, verified-positive flag

    A row is marked `verified_positive` only for the attempt that
    passed validation, executed successfully, and completed its
    step. Failed attempts are still recorded for negative mining and
    preference-pair construction.

    Run-level task outcomes (`success`, `stopped`, answer, error) are
    appended to a sidecar file (`<examples>.outcomes.jsonl`) so the
    attempt log itself stays immutable and eval-compatible.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.outcomes_path = Path(f"{self.path}.outcomes.jsonl")
        self._lock = threading.Lock()

    def _append_jsonl(self, path: Path, payload: dict[str, Any]) -> None:
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        payload,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        default=str,
                    )
                )
                f.write("\n")

    def record(
        self,
        *,
        step: PlanStep,
        messages: Sequence[ConversationMessage],
        available_tools: Sequence[ToolDefinition],
        response: NeutralToolCall | None,
        attempt: int,
        run_id: str | None = None,
        step_id: str | None = None,
        response_text: str | None = None,
        conversation: Sequence[ConversationMessage] | None = None,
        parsed_call: NeutralToolCall | dict[str, Any] | None = None,
        executed_call: NeutralToolCall | dict[str, Any] | None = None,
        coercions: Sequence[str] = (),
        validation_errors: Sequence[str] = (),
        execution: dict[str, Any] | None = None,
        outcome: str = "",
        step_success: bool = False,
        verified_positive: bool = False,
        error: str | None = None,
        provider: str = "",
        model: str = "",
        provider_config: dict[str, Any] | None = None,
        session_id: str | None = None,
        task_outcome: str = "pending",
    ) -> None:
        """Record one attempt. Kept keyword-compatible with older calls.

        Older call sites pass only step/messages/tools/response/attempt;
        the new fields default to safe values while still persisting a
        complete row.
        """

        user_messages = [m for m in messages if m.get("role") == "user"]
        prompt = str(user_messages[-1].get("content", "")) if user_messages else ""

        if not user_messages:
            _logger.warning(
                "Training example recorded with no user message.",
                extra={
                    "event": "training_example_missing_user_message",
                    "step_id": step.step_id,
                    "attempt": attempt,
                },
            )

        out_messages: list[dict[str, Any]] = []
        if prompt:
            out_messages.append({"role": "user", "content": prompt})

        if response is not None:
            out_messages.append(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": response.name,
                                "arguments": json.dumps(
                                    response.arguments,
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                }
            )
        elif response_text is not None:
            out_messages.append(
                {"role": "assistant", "content": response_text}
            )

        tools_fingerprint, schema_hashes = tool_schema_fingerprints(
            available_tools
        )

        raw_call_payload = _call_payload(response)
        parsed_payload = (
            _call_payload(parsed_call)
            if parsed_call is not None
            else raw_call_payload
        )
        executed_payload = (
            _call_payload(executed_call)
            if executed_call is not None
            else raw_call_payload
        )

        if conversation is not None:
            conversation_payload = [
                _serialize_message(message) for message in conversation
            ]
        else:
            conversation_payload = [
                _serialize_message(message) for message in messages
            ]

        example = {
            "schema_version": CAPTURE_SCHEMA_VERSION,
            "record_type": "tool_matcher_attempt",
            "timestamp": _utc_now(),
            "run_id": run_id or get_run_id(),
            "session_id": session_id or "",
            "step_id": step_id or step.step_id,
            "step": step.description,
            "attempt": attempt,
            "role": "tool_matcher",
            "provider": provider,
            "model": model,
            "provider_config": provider_config or {},
            "tools_fingerprint": tools_fingerprint,
            "tool_schema_hashes": schema_hashes,
            "tools": [tool.to_dict() for tool in available_tools],
            "prompt": prompt,
            "messages": out_messages,
            "conversation": conversation_payload,
            "response_text": response_text or "",
            "raw_call": raw_call_payload,
            "parsed_call": parsed_payload,
            "executed_call": executed_payload,
            "coercions": list(coercions),
            "validation_errors": list(validation_errors),
            "validation_passed": (
                response is not None and not validation_errors
            ),
            "execution": execution or {},
            "outcome": outcome
            or (
                "accepted"
                if verified_positive
                else "validation_failed"
                if validation_errors
                else "no_tool_call"
                if response is None
                else "observed"
            ),
            "step_success": bool(step_success),
            "verified_positive": bool(verified_positive),
            "error": error,
            "task_outcome": task_outcome,
        }

        self._append_jsonl(self.path, example)

        _logger.debug(
            "Wrote a training example.",
            extra={
                "event": "training_example_written",
                "path": str(self.path),
                "step_id": step.step_id,
                "attempt": attempt,
                "tool": response.name if response is not None else None,
                "outcome": example["outcome"],
                "verified_positive": example["verified_positive"],
            },
        )

    def record_run_outcome(
        self,
        *,
        run_id: str,
        success: bool,
        stopped: bool = False,
        answer: str = "",
        step_count: int = 0,
        step_successes: int = 0,
        step_failures: int = 0,
        error: str | None = None,
    ) -> None:
        """Append the final run-level outcome to the sidecar file."""

        payload = {
            "schema_version": CAPTURE_SCHEMA_VERSION,
            "record_type": "run_outcome",
            "timestamp": _utc_now(),
            "run_id": run_id,
            "success": bool(success),
            "stopped": bool(stopped),
            "answer": answer,
            "answer_preview": answer[:1000],
            "answer_chars": len(answer),
            "step_count": int(step_count),
            "step_successes": int(step_successes),
            "step_failures": int(step_failures),
            "error": error,
        }
        self._append_jsonl(self.outcomes_path, payload)
        _logger.debug(
            "Wrote a run outcome record.",
            extra={
                "event": "run_outcome_written",
                "path": str(self.outcomes_path),
                "run_id": run_id,
                "success": bool(success),
            },
        )
