"""StepExecutor behavior for steps the model completes without a tool.

Regression coverage for the interactive greeting failure: "Hello"
planned to a single step "Acknowledge the greeting.", the model
answered in plain text (correctly — no tool is needed), and the
executor treated "no tool call proposed" as a validation failure,
demanding a tool call three times before giving up.
"""

from __future__ import annotations

from types import SimpleNamespace

from peanut_tools import ToolExecutor, ToolRegistry

from mcpeanut.config import OrchestrationConfig
from mcpeanut.orchestration.context import RunContext
from mcpeanut.orchestration.models import PlanStep
from mcpeanut.orchestration.step_executor import StepExecutor
from mcpeanut.orchestration.tool_matcher import ToolMatcher

from fakes import FakeMessage, FakeProvider, tool_def


def build_executor(replies, tools=()):
    registry = ToolRegistry(list(tools))
    executor = ToolExecutor(mcp=SimpleNamespace(), registry=registry)
    return StepExecutor(
        tool_matcher=ToolMatcher(FakeProvider(replies)),
        tools=registry,
        executor=executor,
        config=OrchestrationConfig(),
    )


GREETING_STEP = PlanStep(step_id="1", description="Acknowledge the greeting.")


def test_a_text_reply_completes_a_step_with_no_tools_available():
    """The startup-failure case: registry empty (every MCP server
    failed to start), matcher can only answer in prose."""

    executor = build_executor([FakeMessage(content="Hello! How can I help?")])

    result = executor.execute(GREETING_STEP, RunContext(), user_request="Hello")

    assert result.success
    assert result.text == "Hello! How can I help?"
    assert len(result.attempts) == 1


def test_a_text_reply_completes_a_no_tool_step_even_when_tools_exist():
    """With tools loaded the matcher is still asked for a tool call;
    a prose answer completes a step the planner marked
    requires_tool=False, rather than forcing a spurious call. (A
    tool-intended step keeps the correction loop — see
    test_no_tool_call_correction_names_the_available_tools.)"""

    executor = build_executor(
        [FakeMessage(content="Hello! How can I help?")],
        tools=[tool_def("search")],
    )
    step = PlanStep(
        step_id="1",
        description="Acknowledge the greeting.",
        requires_tool=False,
    )

    result = executor.execute(step, RunContext(), user_request="Hello")

    assert result.success
    assert result.text == "Hello! How can I help?"


def test_an_empty_reply_without_a_tool_call_still_fails():
    """Prose acceptance requires actual prose: saying nothing and
    calling nothing remains a (retryable) validation failure."""

    executor = build_executor([FakeMessage(content="")] * 8)

    result = executor.execute(GREETING_STEP, RunContext(), user_request="Hello")

    assert not result.success
    assert result.text == ""
