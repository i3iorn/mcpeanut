from __future__ import annotations

import json

import pytest

from fakes import FakeMessage, FakeProvider
from mcpeanut.agent.messages import NeutralToolCall
from mcpeanut.evaluation import load_eval_cases, run_eval
from mcpeanut.evaluation.dataset import EvalDatasetError

SYSTEM = "you are a tool caller"


def row(tool="read_file", arguments=None, step="read a file", prompt="Step: read a file"):
    """One row in the shape ToolMatcherTrainingWriter emits."""

    return {
        "step": step,
        "attempt": 1,
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file.",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            }
        ],
        "messages": [
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": tool,
                            "arguments": json.dumps(
                                arguments if arguments is not None else {"path": "/a"}
                            ),
                        },
                    }
                ],
            },
        ],
    }


def write_dataset(tmp_path, rows, name="cases.jsonl"):
    path = tmp_path / name
    path.write_text(
        "\n".join(json.dumps(r) if isinstance(r, dict) else r for r in rows),
        encoding="utf-8",
    )
    return path


# ============================================================
# Dataset loading
# ============================================================

def test_a_captured_training_row_loads_as_an_eval_case(tmp_path):
    """The writer's output format is the eval format — a captured
    run must be usable as a dataset with no conversion step."""

    path = write_dataset(tmp_path, [row(arguments={"path": "/etc/hosts"})])

    cases, skipped = load_eval_cases(path)

    assert skipped == []
    assert len(cases) == 1
    assert cases[0].expected_tool == "read_file"
    assert cases[0].expected_arguments == {"path": "/etc/hosts"}
    assert cases[0].prompt == "Step: read a file"
    assert [t.name for t in cases[0].tools] == ["read_file"]


def test_arguments_are_parsed_back_from_their_json_string(tmp_path):
    """The writer stores arguments as a JSON string, so the loader
    must parse them back — comparison has to be structural, or key
    order and whitespace would decide whether a model was correct."""

    path = write_dataset(
        tmp_path, [row(arguments={"path": "/a", "mode": "r"})]
    )

    (case,), _ = load_eval_cases(path)

    # A dict, not the raw string it was stored as.
    assert case.expected_arguments == {"mode": "r", "path": "/a"}


def test_a_malformed_row_is_skipped_not_fatal(tmp_path):
    """These files are appended to by long-running sessions, so a
    truncated final line must not make the dataset unusable."""

    path = write_dataset(
        tmp_path,
        [row(), '{"truncated": ', row(step="second")],
    )

    cases, skipped = load_eval_cases(path)

    assert len(cases) == 2
    assert len(skipped) == 1
    assert skipped[0][0] == 2


def test_a_row_without_a_tool_call_is_skipped(tmp_path):

    bad = {"step": "x", "messages": [{"role": "user", "content": "hi"}]}

    cases, skipped = load_eval_cases(write_dataset(tmp_path, [bad, row()]))

    assert len(cases) == 1
    assert len(skipped) == 1


def test_limit_stops_early(tmp_path):

    path = write_dataset(tmp_path, [row(step=f"s{i}") for i in range(5)])

    cases, _ = load_eval_cases(path, limit=2)

    assert len(cases) == 2


def test_a_missing_dataset_raises_a_clear_error(tmp_path):

    with pytest.raises(EvalDatasetError, match="Unable to read"):
        load_eval_cases(tmp_path / "nope.jsonl")


# ============================================================
# Scoring
# ============================================================

def cases_for(tmp_path, **kwargs):
    return load_eval_cases(write_dataset(tmp_path, [row(**kwargs)]))[0]


def reply(name, arguments):
    return FakeMessage(
        tool_calls=(NeutralToolCall(id="x", name=name, arguments=arguments),)
    )


def test_an_exactly_correct_call_scores_on_both_metrics(tmp_path):

    cases = cases_for(tmp_path, arguments={"path": "/a"})
    provider = FakeProvider([reply("read_file", {"path": "/a"})])

    report = run_eval(provider, cases, system_prompt=SYSTEM)

    assert report.tool_accuracy == 1.0
    assert report.exact_match_accuracy == 1.0
    assert report.failures() == ()


def test_right_tool_wrong_arguments_separates_the_two_metrics(tmp_path):
    """The whole reason for reporting two numbers: fumbled
    arguments is a different, usually easier problem than reaching
    for the wrong tool, and one number would hide which you have."""

    cases = cases_for(tmp_path, arguments={"path": "/a"})
    provider = FakeProvider([reply("read_file", {"path": "/WRONG"})])

    report = run_eval(provider, cases, system_prompt=SYSTEM)

    assert report.tool_accuracy == 1.0
    assert report.exact_match_accuracy == 0.0
    assert "wrong arguments" in report.failures()[0].describe_failure()


def test_the_wrong_tool_fails_both_metrics(tmp_path):

    cases = cases_for(tmp_path)
    provider = FakeProvider([reply("delete_file", {"path": "/a"})])

    report = run_eval(provider, cases, system_prompt=SYSTEM)

    assert report.tool_accuracy == 0.0
    assert "wrong tool" in report.failures()[0].describe_failure()


def test_no_tool_call_is_a_failure_not_a_crash(tmp_path):

    cases = cases_for(tmp_path)
    provider = FakeProvider([FakeMessage(content="I'd rather just talk")])

    report = run_eval(provider, cases, system_prompt=SYSTEM)

    assert report.exact_match_accuracy == 0.0
    assert "no tool call" in report.failures()[0].describe_failure()


def test_a_provider_failure_is_recorded_on_that_case_only(tmp_path):
    """One flaky request must not discard the whole run."""

    cases = load_eval_cases(
        write_dataset(tmp_path, [row(step="a"), row(step="b")])
    )[0]

    provider = FakeProvider(
        [RuntimeError("backend down"), reply("read_file", {"path": "/a"})]
    )

    report = run_eval(provider, cases, system_prompt=SYSTEM)

    assert report.total == 2
    assert report.errors == 1
    assert report.exact_matches == 1
    assert "backend down" in report.failures()[0].describe_failure()


def test_the_report_serializes_for_diffing_two_runs(tmp_path):

    cases = cases_for(tmp_path, arguments={"path": "/a"})
    provider = FakeProvider([reply("read_file", {"path": "/a"})], model="m1")

    summary = run_eval(provider, cases, system_prompt=SYSTEM).to_dict()

    assert summary["model"] == "m1"
    assert summary["exact_match_accuracy"] == 1.0
    assert summary["total"] == 1
