from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from mcpeanut.coding.context import build_task_context
from mcpeanut.coding.models import (
    InvestigationFinding,
    PatchRecord,
    PlanStep as CodingPlanStep,
    TaskRequirements,
    TaskState,
    TaskStatus,
)
from mcpeanut.config import OrchestrationConfig
from mcpeanut.orchestration.context import RunContext
from mcpeanut.orchestration.json_parsing import (
    JSONExtractionError,
    extract_json_object,
    extract_json_value,
)
from mcpeanut.orchestration.models import PlanStep
from mcpeanut.orchestration.planner import Planner
from mcpeanut.orchestration.prompt_blocks import tool_catalog_lines
from mcpeanut.orchestration.stages import StageProviders
from mcpeanut.orchestration.step_executor import StepExecutor
from mcpeanut.orchestration.synthesizer import Synthesizer, budget_for_context
from mcpeanut.orchestration.tool_matcher import ToolMatcher
from mcpeanut.orchestration.validation import coerce_arguments
from mcpeanut.orchestration.verifier import Verifier
from peanut_core.messages import NeutralToolCall
from peanut_tools import ToolDefinition, ToolExecutor, ToolRegistry

from fakes import FakeMCP, FakeMessage, FakeProvider, text_result, tool_def

THINK = "\x3cthink\x3e" + "scratchpad" + "\x3c/think\x3e"


def test_json_extraction_tolerates_reasoning_fences_prose_and_python_literals():
    assert extract_json_object(THINK + '{"x": 1}') == {"x": 1}
    assert extract_json_object("Sure, here it is:\n```json\n{\"a\": [1, 2,]}\n```\nDone.")
    assert extract_json_value("Here: {'ok': True, 'n': None}")["ok"] is True
    assert extract_json_value('prefix {"steps": [{"id": "1"}]} suffix')[
        "steps"
    ][0]["id"] == "1"
    assert extract_json_value("[{'id': 1}]") == [{"id": 1}]

    with pytest.raises(JSONExtractionError):
        extract_json_value("not json at all")


def test_planner_accepts_prose_wrapped_json_and_retry_restates_shape():
    config = OrchestrationConfig()
    provider = FakeProvider(
        [
            FakeMessage(content=THINK + 'Sure!\n```json\n{"steps": [{"id": "1", "description": "do it", "depends_on": []}]}\n```'),
        ]
    )
    planner = Planner(provider, config)
    plan = planner.plan("do it", ToolRegistry([tool_def("fetch")]))
    assert plan.steps[0].description == "do it"

    provider = FakeProvider(
        [
            FakeMessage(content="I cannot format JSON today"),
            FakeMessage(content='{"steps": [{"id": "1", "description": "do it", "depends_on": []}]}'),
        ]
    )
    planner = Planner(provider, config)
    plan = planner.plan("do it", ToolRegistry([tool_def("fetch")]))
    assert plan.steps
    retry_prompt = provider.calls[1].messages[-1]["content"]
    assert "exact shape" in retry_prompt
    assert '"requires_tool"' in retry_prompt


def test_verifier_falls_back_to_plain_pass_fail_and_strips_think_tags():
    assert Verifier._parse_verdict("FAIL: the answer invents a fact").passed is False
    assert Verifier._parse_verdict("PASS: grounded in step results").passed is True
    assert (
        Verifier._parse_verdict(THINK + '{"verdict": "pass", "reason": "ok"}').passed
        is True
    )
    verdict = Verifier._parse_verdict("maybe")
    assert verdict.passed is False


def test_coerce_arguments_normalizes_small_model_type_drift():
    schema = {
        "type": "object",
        "properties": {
            "limit": {"type": "integer"},
            "ratio": {"type": "number"},
            "verbose": {"type": "boolean"},
            "name": {"type": "string"},
            "options": {
                "type": "object",
                "properties": {"deep": {"type": "integer"}},
            },
            "tags": {"type": "array", "items": {"type": "integer"}},
            "note": {"type": ["string", "null"]},
        },
        "required": ["limit"],
    }
    normalized, changes = coerce_arguments(
        schema,
        {
            "limit": "20",
            "ratio": "0.25",
            "verbose": "true",
            "name": 42,
            "options": '{"deep": "3"}',
            "tags": '["1", "2"]',
            "note": "null",
        },
    )

    assert normalized == {
        "limit": 20,
        "ratio": 0.25,
        "verbose": True,
        "name": "42",
        "options": {"deep": 3},
        "tags": [1, 2],
        "note": None,
    }
    assert len(changes) >= 7
    assert isinstance(normalized["limit"], int)
    assert isinstance(normalized["verbose"], bool)


def test_step_executor_executes_coerced_arguments_without_retry():
    call = NeutralToolCall(
        id="c1",
        name="search",
        arguments={"limit": "5", "verbose": "true"},
    )
    provider = FakeProvider([FakeMessage(tool_calls=(call,))])
    tool_definition = ToolDefinition(
        name="search",
        description="search",
        input_schema={
            "type": "object",
            "properties": {
                "limit": {"type": "integer"},
                "verbose": {"type": "boolean"},
            },
            "required": ["limit"],
        },
    )
    registry = ToolRegistry([tool_definition])
    mcp = FakeMCP(results={"search": text_result("found")})
    step_executor = StepExecutor(
        tool_matcher=ToolMatcher(provider),
        tools=registry,
        executor=ToolExecutor(mcp=mcp, registry=registry),
        config=replace(OrchestrationConfig(), lessons_file="", max_step_retries=0),
    )
    step = PlanStep(
        step_id="1",
        description="search with a limit of 5",
        requires_tool=True,
    )

    result = step_executor.execute(step, RunContext(), user_request="search")

    assert result.success
    assert len(result.attempts) == 1
    assert mcp.calls == [("search", {"limit": 5, "verbose": True})]


def test_stage_providers_pass_global_and_role_temperature(monkeypatch):
    created = []

    def fake_create(provider, settings):
        created.append((settings.model, settings.temperature))
        return SimpleNamespace(provider_name=provider, model=settings.model)

    monkeypatch.setattr(
        "mcpeanut.orchestration.stages.create_provider", fake_create
    )
    base = OrchestrationConfig()
    config = replace(
        base,
        temperature=0.2,
        roles=tuple(
            replace(role, temperature=0.7)
            if role.name == "tool_matcher"
            else role
            for role in base.roles
        ),
    )
    providers = StageProviders(
        provider="ollama", default_model="m", config=config
    )
    providers.client("planner")
    providers.client("tool_matcher")
    providers.client("synthesizer")

    assert ("m", 0.2) in created
    assert ("functiongemma:latest", 0.7) in created


def test_synthesizer_budget_scales_with_small_context_and_clips_output():
    default_budget = budget_for_context(32768, 4096)
    small_budget = budget_for_context(2048, 512)
    assert default_budget == (10000, 3000)
    assert small_budget[0] < default_budget[0]
    assert small_budget[1] < default_budget[1]

    provider = FakeProvider([FakeMessage(content="ok")])
    synthesizer = Synthesizer(
        provider, max_context_chars=1200, per_step_chars=400
    )
    step = PlanStep(step_id="1", description="big output", depends_on=())
    from mcpeanut.orchestration.models import Plan

    context = RunContext()
    from mcpeanut.orchestration.models import StepAttempt, StepResult

    result = StepResult(
        step=step,
        success=True,
        attempts=(StepAttempt(1, None, (), text_result("x"), None),),
        result=text_result("x" * 5000),
    )
    context.record(result)
    synthesizer.synthesize(
        "summarize", Plan(steps=(step,)), context, generation=0
    )
    prompt_content = provider.calls[0].messages[0]["content"]
    assert prompt_content.count("x") <= 500


def test_tool_catalog_clips_long_descriptions():
    rendered = tool_catalog_lines(
        [
            ToolDefinition(
                name="long_tool",
                description="word " * 100,
                input_schema={},
            )
        ]
    )
    assert len(rendered.splitlines()[0]) <= len("- long_tool: ") + 160
    assert rendered.endswith("…")


def test_coding_context_is_clipped_and_bounded():
    step = CodingPlanStep(step_id="step_1", description="do " + "x" * 500)
    task = TaskState(
        task_id="t1",
        request="request " + "y" * 5000,
        workspace="/tmp/ws",
        requirements=TaskRequirements(
            desired_outcome="outcome " + "z" * 5000,
            scope="scope " + "s" * 1000,
        ),
        status=TaskStatus.IN_PROGRESS,
        steps=[step],
        patches=[
            PatchRecord(
                patch_id="p1",
                path="a.py",
                diff="+line\n" * 500,
                step_id="step_1",
                applied_at=1.0,
            )
        ],
        findings=[
            InvestigationFinding(
                file_path="a.py",
                symbol="f",
                detail="detail " + "d" * 1000,
            )
        ],
    )

    default_rendered = build_task_context(task, step)
    assert len(default_rendered) <= 6000
    tight = build_task_context(task, step, max_chars=500)
    assert len(tight) <= 500
    assert "truncated" in tight
