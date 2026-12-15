from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from peanut_core.messages import NeutralToolCall
from peanut_tools import ToolDefinition, ToolExecutor, ToolRegistry

from mcpeanut.config import OrchestrationConfig
from mcpeanut.improvement.lessons import (
    LessonStore,
    format_lessons_for_prompt,
    load_lessons,
    retrieve_lessons,
)
from mcpeanut.orchestration.context import RunContext
from mcpeanut.orchestration.example_writer import tool_schema_fingerprints
from mcpeanut.orchestration.models import PlanStep
from mcpeanut.orchestration.planner import Planner
from mcpeanut.orchestration.step_executor import StepExecutor
from mcpeanut.orchestration.tool_matcher import ToolMatcher

from fakes import FakeMCP, FakeMessage, FakeProvider, text_result


SEARCH_DEF = ToolDefinition(
    name="search",
    description="Search records.",
    input_schema={
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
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


def test_scoped_lesson_store_records_scope_and_retrieves_matching_schema(tmp_path):
    path = tmp_path / "lessons.jsonl"
    store = LessonStore(path)
    store.record(
        "Argument limit must be integer",
        "Step s1: Argument limit must be integer",
        source="tool_matcher",
        role="planner",
        tool_name="search",
        tool_schema_hash="hashA",
        tools_fingerprint="fp1",
        run_id="r1",
        provider="fake",
        model="fake-model",
        error_type="validation",
    )
    store.record(
        "stale schema drop",
        "Step s2: stale schema",
        source="tool_matcher",
        role="planner",
        tool_name="search",
        tool_schema_hash="hashOLD",
    )
    store.record(
        "other tool drop",
        "Step s3: other tool",
        source="tool_matcher",
        role="planner",
        tool_name="fetch",
        tool_schema_hash="hashF",
    )
    store.record(
        "different role drop",
        "Step s4: synthesizer role",
        source="tool_matcher",
        role="synthesizer",
        tool_name="search",
        tool_schema_hash="hashA",
    )
    store.record("legacy global keep", "Step s5: old lesson")

    entries = load_lessons(path)
    assert entries[0]["schema_version"] == 2
    assert entries[0]["role"] == "planner"
    assert entries[0]["tool_name"] == "search"
    assert entries[0]["tool_schema_hash"] == "hashA"
    assert entries[0]["run_id"] == "r1"
    assert entries[0]["provider"] == "fake"
    assert entries[0]["timestamp"]

    retrieved = retrieve_lessons(
        path,
        role="planner",
        tool_schemas={"search": "hashA"},
        tools_fingerprint="fp1",
        limit=10,
    )
    signatures = {entry["signature"] for entry in retrieved}
    assert signatures == {"Argument limit must be integer", "legacy global keep"}


def test_retrieval_expires_old_dedupes_and_budget_formats(tmp_path):
    path = tmp_path / "lessons.jsonl"
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    entries = [
        {
            "signature": "old stale lesson",
            "detail": "old detail",
            "timestamp": (now - timedelta(days=40)).isoformat(),
            "role": "planner",
            "tool_name": "search",
            "tool_schema_hash": "hashA",
        },
        {
            "signature": "repeated lesson",
            "detail": "first detail",
            "timestamp": (now - timedelta(days=2)).isoformat(),
            "role": "planner",
            "tool_name": "search",
            "tool_schema_hash": "hashA",
        },
        {
            "signature": "repeated lesson",
            "detail": "latest detail " + "x" * 500,
            "timestamp": (now - timedelta(days=1)).isoformat(),
            "role": "planner",
            "tool_name": "search",
            "tool_schema_hash": "hashA",
        },
    ]
    path.write_text(
        "\n".join(json.dumps(entry) for entry in entries) + "\n",
        encoding="utf-8",
    )

    retrieved = retrieve_lessons(
        path,
        role="planner",
        tool_schemas={"search": "hashA"},
        limit=5,
        max_age_days=30,
        now=now,
    )
    assert [entry["signature"] for entry in retrieved] == ["repeated lesson"]
    assert retrieved[0]["count"] == 2
    assert retrieved[0]["detail"].startswith("latest detail")

    formatted = format_lessons_for_prompt(retrieved, max_chars=120)
    assert len(formatted) <= 120
    assert "tool=search" in formatted
    assert "schema=" in formatted
    assert formatted.endswith("…")
    # Formatting clips the long detail to the prompt budget.
    assert "x" * 100 not in formatted


def test_planner_prompt_injects_only_scoped_lessons_within_budget(tmp_path):
    path = tmp_path / "lessons.jsonl"
    store = LessonStore(path)
    _, hashes = tool_schema_fingerprints((SEARCH_DEF,))
    fp, _ = tool_schema_fingerprints((SEARCH_DEF,))
    matching_detail = "current lesson " + ("d" * 2000)
    for _ in range(3):
        store.record(
            "keep matching lesson",
            matching_detail,
            role="planner",
            tool_name="search",
            tool_schema_hash=hashes["search"],
            tools_fingerprint=fp,
        )
    store.record(
        "drop stale schema",
        "step x: stale schema",
        role="planner",
        tool_name="search",
        tool_schema_hash="stale-hash",
        tools_fingerprint="stale-fp",
    )

    base_config = OrchestrationConfig()
    config = replace(
        base_config,
        lessons_file=str(path),
        lesson_max_injected=2,
        lesson_context_chars=180,
        lesson_max_age_days=30,
    )
    provider = FakeProvider(
        [
            FakeMessage(
                content=json.dumps(
                    {
                        "steps": [
                            {
                                "id": "1",
                                "description": "search",
                                "depends_on": [],
                            }
                        ]
                    }
                )
            )
        ]
    )
    planner = Planner(provider, config)
    planner.plan("find it", ToolRegistry([SEARCH_DEF]))

    system = provider.calls[0].system
    assert system is not None
    assert "keep matching lesson" in system
    assert "drop stale schema" not in system
    assert "<lessons>" in system
    # Detail must be clipped and the injected block bounded by config budget.
    assert "d" * 300 not in system

    base_provider = FakeProvider(
        [
            FakeMessage(
                content=json.dumps(
                    {
                        "steps": [
                            {
                                "id": "1",
                                "description": "search",
                                "depends_on": [],
                            }
                        ]
                    }
                )
            )
        ]
    )
    Planner(base_provider, replace(config, lessons_file="")).plan(
        "find it", ToolRegistry([SEARCH_DEF])
    )
    base_system = base_provider.calls[0].system
    assert base_system is not None
    # Block overhead (header + delimiters) plus configured lesson budget.
    assert len(system) - len(base_system) <= 180 + 120


def test_step_executor_records_scoped_lesson_only_once_on_escalation(tmp_path):
    path = tmp_path / "lessons.jsonl"
    store = LessonStore(path)
    provider = FakeProvider(
        [
            FakeMessage(
                tool_calls=(
                    NeutralToolCall(
                        id="bad1",
                        name="search",
                        arguments={"query": "x", "limit": "bad"},
                    ),
                )
            ),
            FakeMessage(
                tool_calls=(
                    NeutralToolCall(
                        id="bad2",
                        name="search",
                        arguments={"query": "x", "limit": "bad"},
                    ),
                )
            ),
        ]
    )
    tool = ToolDefinition(
        name="search",
        description="Search records.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["query", "limit"],
        },
    )
    registry = ToolRegistry([tool])
    mcp = FakeMCP(results={"search": text_result("ok")})
    executor = StepExecutor(
        tool_matcher=ToolMatcher(provider),
        tools=registry,
        executor=ToolExecutor(mcp=mcp, registry=registry),
        config=replace(
            OrchestrationConfig(),
            lessons_file=str(path),
            max_step_retries=3,
        ),
        lessons=store,
    )

    result = executor.execute(
        PlanStep(step_id="s1", description="search"),
        RunContext(),
        user_request="search",
    )
    assert result.success is False

    lessons = load_lessons(path)
    assert len(lessons) == 1
    lesson = lessons[0]
    assert lesson["role"] == "planner"
    assert lesson["source"] == "tool_matcher"
    assert lesson["tool_name"] == "search"
    _, hashes = tool_schema_fingerprints((tool,))
    assert lesson["tool_schema_hash"] == hashes["search"]
    assert lesson["error_type"] == "validation"
    assert lesson["provider"] == "fake"
    assert lesson["model"] == "fake-model"
    assert lesson["run_id"]

    retrieved = retrieve_lessons(
        path,
        role="planner",
        tool_schemas=hashes,
    )
    assert len(retrieved) == 1
    assert retrieved[0]["tool_name"] == "search"


def test_improve_lessons_cli_filters_scope(tmp_path):
    from mcpeanut.improvement.command import run_improve_command

    path = tmp_path / "lessons.jsonl"
    store = LessonStore(path)
    store.record(
        "show this",
        "detail",
        role="planner",
        tool_name="search",
        tool_schema_hash="h",
    )
    store.record(
        "hide this",
        "detail",
        role="planner",
        tool_name="fetch",
        tool_schema_hash="h2",
    )
    rc = run_improve_command(
        [
            "lessons",
            "--path",
            str(path),
            "--role",
            "planner",
            "--tool",
            "search",
            "--max-age-days",
            "30",
            "--json",
        ]
    )
    assert rc == 0
