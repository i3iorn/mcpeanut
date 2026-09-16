from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcpeanut.tools import ToolDefinition
from ..logging import get_logger

_logger = get_logger("evaluation.dataset")

# ============================================================
# Tool-matching eval cases
# ============================================================
#
# The dataset format is deliberately the same JSONL that
# ToolMatcherTrainingWriter emits (--training-examples), so a
# captured run is directly usable as an eval set with no
# conversion step: the recorded call becomes the expected answer.
#
# That symmetry is the point. Capture a session, delete or fix
# the rows where the matcher got it wrong, and what remains is a
# frozen regression set you can replay against any model — the
# base you started from, or a fine-tune of it.
#


class EvalDatasetError(RuntimeError):
    """A dataset file could not be read or parsed."""


@dataclass(frozen=True, slots=True)
class EvalCase:
    """One recorded tool-matcher turn, replayable against a model."""

    prompt: str
    tools: tuple[ToolDefinition, ...]
    expected_tool: str
    expected_arguments: dict[str, Any]
    step: str = ""
    source_line: int = 0

    @property
    def label(self) -> str:
        """A short human-readable identifier for reports."""

        return self.step or self.prompt.splitlines()[0][:60]


@dataclass
class _ParseState:
    cases: list[EvalCase] = field(default_factory=list)
    skipped: list[tuple[int, str]] = field(default_factory=list)


def load_eval_cases(
    path: str | Path,
    *,
    limit: int | None = None,
) -> tuple[list[EvalCase], list[tuple[int, str]]]:
    """Load eval cases from a training/eval JSONL file.

    Returns `(cases, skipped)`, where `skipped` is a list of
    `(line_number, reason)` for rows that could not be used.

    Malformed rows are reported rather than raised on: these files
    are appended to by long-running sessions, so a single truncated
    final line (a run killed mid-write) should not make the whole
    dataset unusable.
    """

    file_path = Path(path)

    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:

        _logger.error(
            "Unable to read eval dataset.",
            extra={
                "event": "eval_dataset_read_failed",
                "path": str(file_path),
                "error": str(exc),
            },
        )

        raise EvalDatasetError(
            f"Unable to read eval dataset '{file_path}': {exc}"
        ) from exc

    state = _ParseState()

    for line_number, line in enumerate(raw_text.splitlines(), start=1):

        line = line.strip()

        if not line:
            continue

        try:
            case = _case_from_row(json.loads(line), line_number)
        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            _logger.debug(
                "Skipping unparsable eval dataset row.",
                extra={
                    "event": "eval_dataset_row_skipped",
                    "path": str(file_path),
                    "line_number": line_number,
                    "error": str(exc),
                },
            )
            state.skipped.append((line_number, str(exc)))
            continue

        state.cases.append(case)

        if limit is not None and len(state.cases) >= limit:
            break

    _logger.info(
        "Loaded eval dataset.",
        extra={
            "event": "eval_dataset_loaded",
            "path": str(file_path),
            "case_count": len(state.cases),
            "skipped_count": len(state.skipped),
        },
    )

    return state.cases, state.skipped


def _case_from_row(row: Any, line_number: int) -> EvalCase:
    """Turn one parsed JSONL row into an EvalCase."""

    if not isinstance(row, dict):
        raise ValueError("row is not a JSON object")

    messages = row.get("messages")

    if not isinstance(messages, list):
        raise ValueError("row has no 'messages' list")

    prompt = _last_user_content(messages)
    call = _expected_call(messages)

    return EvalCase(
        prompt=prompt,
        tools=tuple(_tool_definitions(row.get("tools", []))),
        expected_tool=call["name"],
        expected_arguments=call["arguments"],
        step=str(row.get("step", "")),
        source_line=line_number,
    )


def _last_user_content(messages: list[Any]) -> str:

    contents = [
        message.get("content", "")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "user"
    ]

    if not contents or not str(contents[-1]).strip():
        raise ValueError("row has no non-empty user message")

    return str(contents[-1])


def _expected_call(messages: list[Any]) -> dict[str, Any]:
    """Extract the recorded tool call that is the expected answer."""

    for message in messages:

        if not isinstance(message, dict):
            continue

        if message.get("role") != "assistant":
            continue

        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            continue

        function = tool_calls[0].get("function", {})
        name = function.get("name")

        if not name:
            raise ValueError("recorded tool call has no name")

        # The writer stores arguments as a JSON *string* (that is
        # the shape the OpenAI-style function-call format uses),
        # so it has to be parsed back to compare structurally
        # rather than by string equality — key order and
        # whitespace must not decide whether a model was correct.
        raw_arguments = function.get("arguments", "{}")

        if isinstance(raw_arguments, str):
            arguments = json.loads(raw_arguments or "{}")
        elif isinstance(raw_arguments, dict):
            arguments = raw_arguments
        else:
            raise ValueError("recorded tool call arguments are not an object")

        if not isinstance(arguments, dict):
            raise ValueError("recorded tool call arguments are not an object")

        return {"name": str(name), "arguments": arguments}

    raise ValueError("row has no assistant message with a tool call")


def _tool_definitions(raw_tools: Any) -> list[ToolDefinition]:

    if not isinstance(raw_tools, list):
        raise ValueError("row 'tools' is not a list")

    definitions: list[ToolDefinition] = []

    for entry in raw_tools:

        if not isinstance(entry, dict):
            raise ValueError("a tool entry is not an object")

        name = entry.get("name")

        if not name:
            raise ValueError("a tool entry has no name")

        definitions.append(
            ToolDefinition(
                name=str(name),
                description=str(entry.get("description", "")),
                input_schema=entry.get("input_schema") or {},
            )
        )

    return definitions
