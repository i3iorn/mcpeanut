from __future__ import annotations

import json

import pytest

from peanut_core.messages import NeutralToolCall
from peanut_tools import ToolDefinition, ToolExecutor, ToolRegistry

from mcpeanut.config import OrchestrationConfig
from mcpeanut.finetune import export_dataset, generate_synthetic_dataset
from mcpeanut.orchestration import Orchestrator
from mcpeanut.orchestration.context import RunContext
from mcpeanut.orchestration.example_writer import (
    ToolMatcherTrainingWriter,
    tool_schema_fingerprints,
)
from mcpeanut.orchestration.models import PlanStep
from mcpeanut.orchestration.step_executor import StepExecutor
from mcpeanut.orchestration.tool_matcher import ToolMatcher

from fakes import FakeMCP, FakeMessage, FakeProvider, text_result


SEARCH_DEF = ToolDefinition(
    name="search",
    description="Search records.",
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "verbose": {"type": "boolean"},
        },
        "required": ["query", "limit"],
    },
)

FETCH_DEF = ToolDefinition(
    name="fetch",
    description="Fetch a URL.",
    input_schema={
        "type": "object",
        "properties": {"url": {"type": "string"}},
        "required": ["url"],
    },
)


def read_jsonl(path):
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _seed_success_row(
    writer: ToolMatcherTrainingWriter,
    *,
    run_id: str,
    prompt: str,
    call: NeutralToolCall,
    step_id: str = "s1",
    attempt: int = 1,
    tools=(SEARCH_DEF,),
):
    step = PlanStep(step_id=step_id, description=prompt)
    writer.record(
        step=step,
        messages=[{"role": "user", "content": prompt}],
        available_tools=tools,
        response=call,
        attempt=attempt,
        run_id=run_id,
        step_id=step_id,
        parsed_call=call,
        executed_call=call,
        outcome="accepted",
        step_success=True,
        verified_positive=True,
        provider="fake",
        model="fake-model",
    )


def _seed_failed_row(
    writer: ToolMatcherTrainingWriter,
    *,
    run_id: str,
    prompt: str,
    call: NeutralToolCall | None,
    outcome: str,
    step_id: str = "s1",
    attempt: int = 1,
    validation_errors=(),
    tools=(SEARCH_DEF,),
):
    step = PlanStep(step_id=step_id, description=prompt)
    writer.record(
        step=step,
        messages=[{"role": "user", "content": prompt}],
        available_tools=tools,
        response=call,
        attempt=attempt,
        run_id=run_id,
        step_id=step_id,
        parsed_call=call,
        executed_call=call,
        validation_errors=list(validation_errors),
        outcome=outcome,
        step_success=False,
        verified_positive=False,
        error="; ".join(validation_errors) or None,
        provider="fake",
        model="fake-model",
    )


def build_capture_orchestrator(examples_path, tool_defs):
    registry = ToolRegistry(list(tool_defs))
    mcp = FakeMCP(
        results={tool.name: text_result(f"{tool.name} ran") for tool in tool_defs}
    )
    orchestrator = Orchestrator(
        default_model="m",
        mcp=mcp,
        tools=registry,
        config=OrchestrationConfig(),
        training_examples_path=str(examples_path),
    )
    return orchestrator, mcp


def test_orchestrator_captures_every_attempt_and_run_outcome(tmp_path):
    examples_path = tmp_path / "examples.jsonl"
    orchestrator, _mcp = build_capture_orchestrator(
        examples_path, tool_defs=[SEARCH_DEF]
    )

    invalid = NeutralToolCall(
        id="bad", name="search", arguments={"query": "x", "limit": "bad"}
    )
    valid = NeutralToolCall(
        id="good", name="search", arguments={"query": "x", "limit": 5}
    )
    orchestrator.tool_matcher_client = FakeProvider(
        [FakeMessage(tool_calls=(invalid,)), FakeMessage(tool_calls=(valid,))]
    )
    orchestrator.tool_matcher.provider = orchestrator.tool_matcher_client
    orchestrator.planner_client = FakeProvider(
        [
            FakeMessage(
                content=json.dumps(
                    {
                        "steps": [
                            {
                                "id": "1",
                                "description": "search x",
                                "depends_on": [],
                            }
                        ]
                    }
                )
            )
        ]
    )
    orchestrator.planner.provider = orchestrator.planner_client
    orchestrator.synthesizer_client = FakeProvider(
        [FakeMessage(content="final answer")]
    )
    orchestrator.synthesizer.provider = orchestrator.synthesizer_client

    result = orchestrator.run("search x")

    assert result.success
    rows = read_jsonl(examples_path)
    assert len(rows) == 2

    failed, accepted = rows
    assert failed["outcome"] == "validation_failed"
    assert failed["verified_positive"] is False
    assert failed["step_success"] is False
    assert failed["validation_errors"]
    assert failed["execution"]["attempted"] is False

    assert accepted["outcome"] == "accepted"
    assert accepted["verified_positive"] is True
    assert accepted["step_success"] is True
    assert accepted["execution"]["success"] is True
    assert accepted["parsed_call"] == {
        "name": "search",
        "arguments": {"query": "x", "limit": 5},
    }

    for row in rows:
        assert row["schema_version"] == 2
        assert row["run_id"]
        assert row["step_id"] == "1"
        assert row["provider"] == "fake"
        assert row["model"] == "fake-model"
        assert row["timestamp"]
        assert row["tools_fingerprint"]
        assert "search" in row["tool_schema_hashes"]
        assert row["conversation"]
        assert row["task_outcome"] == "pending"

    outcomes = read_jsonl(orchestrator.training_example_writer.outcomes_path)
    assert len(outcomes) == 1
    assert outcomes[0]["record_type"] == "run_outcome"
    assert outcomes[0]["run_id"] == rows[0]["run_id"] == rows[1]["run_id"]
    assert outcomes[0]["success"] is True
    assert outcomes[0]["answer"] == "final answer"
    assert outcomes[0]["step_count"] == 1
    assert outcomes[0]["step_successes"] == 1


def test_step_executor_captures_coercion_provenance(tmp_path):
    examples_path = tmp_path / "examples.jsonl"
    writer = ToolMatcherTrainingWriter(examples_path)
    provider = FakeProvider(
        [
            FakeMessage(
                tool_calls=(
                    NeutralToolCall(
                        id="c",
                        name="search",
                        arguments={"query": "x", "limit": "7", "verbose": "true"},
                    ),
                )
            )
        ]
    )
    registry = ToolRegistry([SEARCH_DEF])
    mcp = FakeMCP(results={"search": text_result("ok")})
    executor = StepExecutor(
        tool_matcher=ToolMatcher(provider),
        tools=registry,
        executor=ToolExecutor(mcp=mcp, registry=registry),
        config=OrchestrationConfig(
            max_step_retries=0, lessons_file=""
        ),
        training_example_writer=writer,
    )
    result = executor.execute(
        PlanStep(step_id="s1", description="search"),
        RunContext(),
        user_request="search x",
    )

    assert result.success
    (row,) = read_jsonl(examples_path)
    assert row["parsed_call"]["arguments"]["limit"] == "7"
    assert row["executed_call"]["arguments"]["limit"] == 7
    assert row["executed_call"]["arguments"]["verbose"] is True
    assert row["coercions"]
    assert row["verified_positive"] is True
    assert row["provider"] == "fake"
    assert row["model"] == "fake-model"


def test_tool_schema_fingerprints_track_schema_changes():
    fp1, hashes1 = tool_schema_fingerprints([SEARCH_DEF])
    changed = ToolDefinition(
        name="search",
        description="Search records.",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )
    fp2, hashes2 = tool_schema_fingerprints([changed])
    assert fp1 != fp2
    assert hashes1["search"] != hashes2["search"]


def test_export_builds_verified_split_dedup_and_preference_pairs(tmp_path):
    capture = tmp_path / "examples.jsonl"
    writer = ToolMatcherTrainingWriter(capture)
    valid = NeutralToolCall(
        id="v", name="search", arguments={"query": "hello", "limit": 5}
    )
    invalid = NeutralToolCall(
        id="b", name="search", arguments={"query": "hello", "limit": "nan"}
    )

    # run1: failed attempt then accepted; outcome success
    _seed_failed_row(
        writer,
        run_id="run1",
        prompt="find hello",
        call=invalid,
        outcome="validation_failed",
        attempt=1,
        validation_errors=("Argument 'limit' must be of type 'integer'",),
    )
    _seed_success_row(
        writer, run_id="run1", prompt="find hello", call=valid, attempt=2
    )
    writer.record_run_outcome(
        run_id="run1", success=True, answer="done", step_count=1, step_successes=1
    )

    # run2: accepted but excluded as frozen eval
    other = NeutralToolCall(
        id="o", name="fetch", arguments={"url": "https://example.com"}
    )
    _seed_success_row(
        writer,
        run_id="run2",
        prompt="fetch page",
        call=other,
        tools=(SEARCH_DEF, FETCH_DEF),
    )
    writer.record_run_outcome(run_id="run2", success=True)
    frozen_eval = tmp_path / "frozen_eval.jsonl"
    frozen_eval.write_text(
        json.dumps(
            {
                "step": "fetch page",
                "tools": [SEARCH_DEF.to_dict(), FETCH_DEF.to_dict()],
                "messages": [
                    {"role": "user", "content": "fetch page"},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "fetch",
                                    "arguments": json.dumps(
                                        {"url": "https://example.com"}
                                    ),
                                },
                            }
                        ],
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # run3: accepted call but run outcome failed -> excluded from SFT
    run3_call = NeutralToolCall(
        id="r3", name="search", arguments={"query": "failed run", "limit": 1}
    )
    _seed_success_row(
        writer, run_id="run3", prompt="search failed run", call=run3_call
    )
    writer.record_run_outcome(run_id="run3", success=False, answer="")

    # run4: near-duplicate of run1 (higher limit but same query/signature)
    near_call = NeutralToolCall(
        id="n", name="search", arguments={"query": "hello", "limit": 5}
    )
    _seed_success_row(
        writer, run_id="run4", prompt="find hello", call=near_call
    )
    writer.record_run_outcome(run_id="run4", success=True)

    # run5: distinct accepted example so a second split group exists
    run5_call = NeutralToolCall(
        id="r5", name="fetch", arguments={"url": "https://other.example"}
    )
    _seed_success_row(
        writer,
        run_id="run5",
        prompt="fetch other page",
        call=run5_call,
        tools=(SEARCH_DEF, FETCH_DEF),
    )
    writer.record_run_outcome(run_id="run5", success=True)

    out_dir = tmp_path / "exported"
    summary = export_dataset(
        capture,
        out_dir,
        exclude_eval_paths=[frozen_eval],
        eval_fraction=0.5,
        seed=7,
    )

    train = read_jsonl(out_dir / "sft_train.jsonl")
    eval_rows = read_jsonl(out_dir / "sft_eval.jsonl")
    prefs = read_jsonl(out_dir / "preferences.jsonl")

    assert summary["sft_train"] + summary["sft_eval"] == 2
    assert len(train) == 1 and len(eval_rows) == 1
    assert summary["excluded_frozen_eval"] == 1
    assert summary["duplicates_removed"]["total"] >= 1
    assert summary["tools"] == {"fetch": 1, "search": 1} or summary["tools"] == {
        "search": 2
    }
    assert summary["skipped"]["task_outcome_not_verified"] == 1
    assert len(prefs) == 1
    assert prefs[0]["chosen"]["name"] == "search"
    assert prefs[0]["chosen"]["arguments"] == {"query": "hello", "limit": 5}
    assert prefs[0]["rejected"]["arguments"] == {"query": "hello", "limit": "nan"}
    assert prefs[0]["rejection_reason"] == "validation_failed"

    # Split is by whole run group, never rows.
    split_by_run = {row["run_id"]: row["split"] for row in train + eval_rows}
    assert set(split_by_run.values()) == {"train", "eval"}
    assert (out_dir / "summary.json").exists()

    # Exported eval rows are directly consumable by mcpeanut eval.
    from mcpeanut.evaluation import load_eval_cases

    cases, skipped = load_eval_cases(out_dir / "sft_eval.jsonl")
    assert len(cases) == 1 and not skipped
    assert cases[0].expected_tool in {"search", "fetch"}


def test_export_schema_validation_and_allow_unverified(tmp_path):
    capture = tmp_path / "examples.jsonl"
    writer = ToolMatcherTrainingWriter(capture)
    bad = NeutralToolCall(
        id="bad", name="search", arguments={"query": "x", "limit": "not-int"}
    )
    _seed_success_row(writer, run_id="rbad", prompt="bad schema", call=bad)
    writer.record_run_outcome(run_id="rbad", success=True)

    result = export_dataset(capture, tmp_path / "out1")
    assert result["sft_total"] == 0
    assert result["skipped"]["schema_invalid"] == 1

    # A verified-positive capture without a task-outcome sidecar is excluded
    # by default, but admitted only when explicitly allowed for legacy data.
    legacy_capture = tmp_path / "legacy.jsonl"
    legacy_writer = ToolMatcherTrainingWriter(legacy_capture)
    legacy_writer.record(
        step=PlanStep(step_id="1", description="legacy row"),
        messages=[{"role": "user", "content": "legacy row"}],
        available_tools=[SEARCH_DEF],
        response=NeutralToolCall(
            id="x", name="search", arguments={"query": "x", "limit": 2}
        ),
        attempt=1,
        parsed_call=NeutralToolCall(
            id="x", name="search", arguments={"query": "x", "limit": 2}
        ),
        executed_call=NeutralToolCall(
            id="x", name="search", arguments={"query": "x", "limit": 2}
        ),
        outcome="accepted",
        step_success=True,
        verified_positive=True,
    )

    strict = export_dataset(legacy_capture, tmp_path / "out_strict")
    assert strict["sft_total"] == 0
    assert strict["skipped"]["task_outcome_not_verified"] == 1

    relaxed = export_dataset(
        legacy_capture, tmp_path / "out_relaxed", allow_unverified=True
    )
    assert relaxed["sft_total"] == 1
    assert relaxed["skipped"] == {}


def test_finetune_cli_export_and_synthesize(tmp_path):
    from mcpeanut.cli.finetune_command import run_finetune_command

    capture = tmp_path / "examples.jsonl"
    writer = ToolMatcherTrainingWriter(capture)
    call = NeutralToolCall(
        id="v", name="search", arguments={"query": "hello", "limit": 5}
    )
    _seed_success_row(writer, run_id="r1", prompt="find hello", call=call)
    writer.record_run_outcome(run_id="r1", success=True)

    out_dir = tmp_path / "cli_export"
    rc = run_finetune_command(
        ["export", str(capture), "--out", str(out_dir), "--eval-fraction", "0", "--json"]
    )
    assert rc == 0
    assert (out_dir / "sft_train.jsonl").exists()
    assert (out_dir / "summary.json").exists()

    synth_out = tmp_path / "synthetic.jsonl"
    rc = run_finetune_command(
        [
            "synthesize",
            str(capture),
            "--out",
            str(synth_out),
            "--count",
            "1",
            "--seed",
            "3",
        ]
    )
    assert rc == 0
    records = read_jsonl(synth_out)
    assert any(record["kind"] == "valid" for record in records)
    assert any(record["kind"] == "wrong_tool" for record in records)


def test_synthetic_generator_creates_valid_and_controlled_failures(tmp_path):
    seed_file = tmp_path / "seed.jsonl"
    seed_file.write_text(
        json.dumps(
            {
                "step": "search records",
                "prompt": "Find hello",
                "tools": [SEARCH_DEF.to_dict(), FETCH_DEF.to_dict()],
                "messages": [{"role": "user", "content": "Find hello"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out1 = tmp_path / "synth1.jsonl"
    summary1 = generate_synthetic_dataset(seed_file, out1, count=2, seed=42)
    records1 = read_jsonl(out1)
    kinds = {record["kind"] for record in records1}
    assert {"valid", "wrong_tool", "extra_argument", "missing_argument",
            "wrong_type", "malformed_arguments"} <= kinds
    assert summary1["by_kind"]["valid"] == 2
    valid = [r for r in records1 if r["kind"] == "valid"]
    assert all(r["schema_valid"] and r["should_accept"] for r in valid)
    for kind in ("extra_argument", "missing_argument", "wrong_type", "malformed_arguments"):
        bad = [r for r in records1 if r["kind"] == kind]
        assert bad and all(not r["schema_valid"] and not r["should_accept"] for r in bad)
    wrong_tools = [r for r in records1 if r["kind"] == "wrong_tool"]
    assert wrong_tools and all(not r["should_accept"] for r in wrong_tools)
    assert all(r["synthetic"] is True for r in records1)
    assert all(r["chosen"] is not None for r in records1 if r["kind"] != "valid")

    out2 = tmp_path / "synth2.jsonl"
    generate_synthetic_dataset(seed_file, out2, count=2, seed=42)
    assert out1.read_text() == out2.read_text()

    with pytest.raises(ValueError):
        generate_synthetic_dataset(
            tmp_path / "empty.jsonl", tmp_path / "none.jsonl", count=1
        )
