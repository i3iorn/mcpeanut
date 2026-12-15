from __future__ import annotations

import json

from peanut_core.messages import NeutralToolCall, assistant_message, user_message
from mcpeanut.orchestration.example_writer import ToolMatcherTrainingWriter
from mcpeanut.orchestration.models import PlanStep

from fakes import tool_def


def read_lines(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_record_matches_the_orchestrator_call_site(tmp_path):
    """This is the signature the previous version didn't have:
    orchestrator.py calls record(step=, messages=, available_tools=,
    response=, attempt=), not record(messages=, tool_call=)."""

    writer = ToolMatcherTrainingWriter(tmp_path / "examples.jsonl")

    step = PlanStep(step_id="1", description="do the thing")
    call = NeutralToolCall(id="c0", name="search", arguments={"q": "x"})

    # Mirrors what ToolMatcher.propose() leaves behind: its own
    # reply already appended after the user turn that prompted it.
    messages = [
        user_message("Step: do the thing"),
        assistant_message(tool_calls=(call,)),
    ]

    writer.record(
        step=step,
        messages=messages,
        available_tools=(tool_def("search"),),
        response=call,
        attempt=1,
    )

    (example,) = read_lines(tmp_path / "examples.jsonl")

    assert example["step"] == "do the thing"
    assert example["attempt"] == 1
    assert example["tools"] == [
        {
            "name": "search",
            "description": "A test tool.",
            "input_schema": {"type": "object", "properties": {}},
        }
    ]


def test_the_recorded_user_turn_is_the_prompt_not_the_reply(tmp_path):
    """messages[-1] at the time record() is called is the
    assistant's own tool-calling reply (empty content), not the
    user turn that produced it — reaching for [-1] would record an
    empty "user" message every single time."""

    writer = ToolMatcherTrainingWriter(tmp_path / "examples.jsonl")

    step = PlanStep(step_id="1", description="do the thing")
    call = NeutralToolCall(id="c0", name="search", arguments={})

    messages = [
        user_message("Step: do the thing"),
        assistant_message(tool_calls=(call,)),
    ]

    writer.record(
        step=step,
        messages=messages,
        available_tools=(tool_def("search"),),
        response=call,
        attempt=1,
    )

    (example,) = read_lines(tmp_path / "examples.jsonl")

    user_turn = next(m for m in example["messages"] if m["role"] == "user")
    assert user_turn["content"] == "Step: do the thing"


def test_the_tool_call_arguments_and_name_are_recorded(tmp_path):

    writer = ToolMatcherTrainingWriter(tmp_path / "examples.jsonl")

    step = PlanStep(step_id="1", description="do the thing")
    call = NeutralToolCall(id="c0", name="search", arguments={"q": "x"})

    writer.record(
        step=step,
        messages=[user_message("Step: do the thing")],
        available_tools=(tool_def("search"),),
        response=call,
        attempt=1,
    )

    (example,) = read_lines(tmp_path / "examples.jsonl")

    assistant_turn = next(
        m for m in example["messages"] if m["role"] == "assistant"
    )
    function = assistant_turn["tool_calls"][0]["function"]
    assert function["name"] == "search"
    assert json.loads(function["arguments"]) == {"q": "x"}


def test_a_turn_with_no_proposed_call_is_recorded_for_negative_mining(tmp_path):
    """Every attempt is captured; an empty proposal is a negative
    example (no_tool_call), not discarded."""

    writer = ToolMatcherTrainingWriter(tmp_path / "examples.jsonl")

    writer.record(
        step=PlanStep(step_id="1", description="do the thing"),
        messages=[user_message("Step: do the thing")],
        available_tools=(tool_def("search"),),
        response=None,
        attempt=1,
    )

    (example,) = read_lines(tmp_path / "examples.jsonl")
    assert example["raw_call"] is None
    assert example["outcome"] == "no_tool_call"
    assert example["verified_positive"] is False
    assert example["validation_passed"] is False


def test_a_turn_with_no_user_message_is_recorded_without_prompt(tmp_path):
    """Defensive: even a malformed turn is recorded for diagnostics,
    with an empty prompt and a warning rather than silently dropped."""

    writer = ToolMatcherTrainingWriter(tmp_path / "examples.jsonl")

    call = NeutralToolCall(id="c0", name="search", arguments={})

    writer.record(
        step=PlanStep(step_id="1", description="do the thing"),
        messages=[assistant_message(tool_calls=(call,))],
        available_tools=(tool_def("search"),),
        response=call,
        attempt=1,
    )

    (example,) = read_lines(tmp_path / "examples.jsonl")
    assert example["prompt"] == ""
    assert example["raw_call"] == {"name": "search", "arguments": {}}


def test_multiple_records_append_as_separate_jsonl_lines(tmp_path):

    writer = ToolMatcherTrainingWriter(tmp_path / "examples.jsonl")
    step = PlanStep(step_id="1", description="do the thing")

    for i in range(3):
        call = NeutralToolCall(id=f"c{i}", name="search", arguments={"n": i})
        writer.record(
            step=step,
            messages=[user_message("Step: do the thing")],
            available_tools=(tool_def("search"),),
            response=call,
            attempt=i + 1,
        )

    lines = read_lines(tmp_path / "examples.jsonl")
    assert [line["attempt"] for line in lines] == [1, 2, 3]
