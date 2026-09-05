from __future__ import annotations

from mcpeanut.mcp_client import MCPToolResult
from mcpeanut.orchestration.context import RunContext
from mcpeanut.orchestration.models import PlanStep, StepResult


def make_result(
    step_id: str,
    description: str,
    *,
    success: bool = True,
    text: str = "",
) -> StepResult:

    result = (
        MCPToolResult(content=[{"type": "text", "text": text}]) if text else None
    )

    return StepResult(
        step=PlanStep(step_id=step_id, description=description),
        success=success,
        attempts=(),
        result=result,
    )


def test_a_reused_step_id_in_a_later_generation_does_not_overwrite_the_earlier_one():
    """The bug this locks in: a replanned attempt is free to reuse
    an id an earlier, abandoned attempt already used. Without a
    generation tag, record() would silently clobber the earlier
    result, corrupting the run's own audit trail."""

    context = RunContext()

    context.record(make_result("1", "old task"), generation=0)
    context.record(make_result("1", "new task"), generation=1)

    assert len(context.all_results()) == 2

    descriptions = {r.step.description for r in context.all_results()}
    assert descriptions == {"old task", "new task"}


def test_result_for_and_is_complete_are_scoped_to_a_generation():

    context = RunContext()
    context.record(make_result("1", "old task"), generation=0)

    assert context.is_complete("1", generation=0)
    assert not context.is_complete("1", generation=1)

    assert context.result_for("1", generation=0).step.description == "old task"
    assert context.result_for("1", generation=1) is None


def test_render_for_step_reads_the_matching_generation():
    """Not just a non-collision check: the two generations' step
    '1' must be genuinely distinguishable, not merely two entries
    that both happen to resolve to whichever was recorded last."""

    context = RunContext()
    context.record(make_result("1", "old task", text="old output"), generation=0)
    context.record(make_result("1", "new task", text="new output"), generation=1)

    dependent = PlanStep(step_id="2", description="uses step 1", depends_on=("1",))

    rendered_old = context.render_for_step(dependent, max_chars=200, generation=0)
    rendered_new = context.render_for_step(dependent, max_chars=200, generation=1)

    assert "old output" in rendered_old and "new output" not in rendered_old
    assert "new output" in rendered_new and "old output" not in rendered_new


def test_default_generation_is_zero_for_single_attempt_callers():
    """Every per-attempt caller (Orchestrator's plan_context) never
    passes generation explicitly; the default must keep working
    exactly as it did before generations existed."""

    context = RunContext()
    context.record(make_result("1", "only task"))

    assert context.is_complete("1")
    assert context.result_for("1").step.description == "only task"
