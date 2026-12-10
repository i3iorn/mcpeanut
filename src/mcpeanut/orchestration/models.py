from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from peanut_mcp import MCPToolResult
from ..utils import CanBeLogged


# ============================================================
# Errors
# ============================================================


class OrchestrationError(Exception):
    """Base class for orchestration-harness errors."""


class PlanningError(OrchestrationError):
    """The planner failed to produce a usable plan."""


class ToolMatchError(OrchestrationError):
    """The tool matcher failed to produce a usable tool call."""


class CircuitBreakerTripped(OrchestrationError):
    """A step exhausted its retry budget without succeeding."""

    def __init__(self, step: "PlanStep", attempts: list["StepAttempt"]):

        self.step = step
        self.attempts = attempts

        super().__init__(
            f"Step '{step.step_id}' ({step.description!r}) failed "
            f"after {len(attempts)} attempt(s)."
        )


# ============================================================
# Plan
# ============================================================


@dataclass(frozen=True, slots=True)
class PlanStep:
    """One step of a plan, as produced by the planner model."""

    step_id: str
    description: str
    depends_on: tuple[str, ...] = ()
    # False for steps accomplished by answering rather than by
    # calling a tool ("acknowledge the greeting", "summarize the
    # previous result"). Defaults True: a step is presumed to need
    # its tool unless the planner says otherwise, so plans written
    # before this field existed keep the tool-demanding behavior.
    requires_tool: bool = True

    @classmethod
    def from_raw(cls, raw: Any, *, index: int) -> "PlanStep":

        if not isinstance(raw, dict):
            raise PlanningError(
                f"Step {index} is not a JSON object."
            )

        description = raw.get("description")

        if not isinstance(description, str) or not description.strip():
            raise PlanningError(
                f"Step {index} is missing a non-empty 'description'."
            )

        step_id = raw.get("id", str(index))

        if not isinstance(step_id, str) or not step_id.strip():
            step_id = str(index)

        depends_on_raw = raw.get("depends_on", [])

        if depends_on_raw is None:
            depends_on_raw = []

        if not isinstance(depends_on_raw, list):
            raise PlanningError(
                f"Step {index} 'depends_on' must be a list of step ids."
            )

        depends_on = tuple(
            str(dep) for dep in depends_on_raw
        )

        requires_tool_raw = raw.get("requires_tool", True)
        if isinstance(requires_tool_raw, bool):
            requires_tool = requires_tool_raw
        else:
            requires_tool = str(requires_tool_raw).strip().lower() not in {
                "false",
                "no",
                "0",
            }

        return cls(
            step_id=step_id.strip(),
            description=description.strip(),
            depends_on=depends_on,
            requires_tool=requires_tool,
        )


@dataclass(frozen=True, slots=True)
class Plan:
    """An ordered, validated list of steps."""

    steps: tuple[PlanStep, ...]

    @classmethod
    def from_raw(cls, raw: Any, *, max_steps: int) -> "Plan":
        """
        Parse and validate a planner's raw JSON output.

        Accepts either a bare JSON list of steps, or an object
        of the form {"steps": [...]}.
        """

        if isinstance(raw, dict):
            raw_steps = raw.get("steps")
        else:
            raw_steps = raw

        if not isinstance(raw_steps, list):
            raise PlanningError(
                "Plan must be a JSON array of steps, or an object "
                "with a 'steps' array."
            )

        if not raw_steps:
            raise PlanningError(
                "Plan must contain at least one step."
            )

        if len(raw_steps) > max_steps:
            raise PlanningError(
                f"Plan has {len(raw_steps)} steps, which exceeds the "
                f"configured maximum of {max_steps}."
            )

        steps = tuple(
            PlanStep.from_raw(raw_step, index=index)
            for index, raw_step in enumerate(raw_steps)
        )

        ids = [step.step_id for step in steps]

        # O(n) duplicate detection using a set instead of O(n²) count.
        seen: set[str] = set()
        duplicates: set[str] = set()
        for sid in ids:
            if sid in seen:
                duplicates.add(sid)
            seen.add(sid)

        if duplicates:
            raise PlanningError(
                f"Plan has duplicate step ids: {sorted(duplicates)}"
            )

        known_ids = set(ids)

        for step in steps:

            unknown = [
                dep for dep in step.depends_on if dep not in known_ids
            ]

            if unknown:
                raise PlanningError(
                    f"Step '{step.step_id}' depends on unknown step(s): "
                    f"{unknown}"
                )

            if step.step_id in step.depends_on:
                raise PlanningError(
                    f"Step '{step.step_id}' cannot depend on itself."
                )

        cls._check_acyclic(steps)

        return cls(steps=steps)

    @staticmethod
    def _check_acyclic(steps: tuple[PlanStep, ...]) -> None:

        by_id = {step.step_id: step for step in steps}
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(step_id: str) -> None:

            if step_id in visited:
                return

            if step_id in visiting:
                raise PlanningError(
                    f"Plan contains a dependency cycle involving "
                    f"step '{step_id}'."
                )

            visiting.add(step_id)

            for dep in by_id[step_id].depends_on:
                visit(dep)

            visiting.discard(step_id)
            visited.add(step_id)

        for step in steps:
            visit(step.step_id)

    def step(self, step_id: str) -> PlanStep:
        for step in self.steps:
            if step.step_id == step_id:
                return step
        raise KeyError(step_id)


# ============================================================
# Tool matching
# ============================================================


@dataclass(frozen=True, slots=True)
class ToolCallProposal:
    """A tool name + arguments proposed by the tool-matcher model.

    Deliberately distinct from runner.tools.ToolCall: a proposal
    is what the matcher suggested and has not yet been validated
    against the tool's schema, whereas a ToolCall is something
    the executor is willing to run.
    """

    name: str
    arguments: dict[str, Any]


# ============================================================
# Step / run results
# ============================================================


@dataclass(frozen=True, slots=True)
class StepAttempt:
    """One attempt (of possibly several) at completing a step."""

    attempt_number: int
    proposal: ToolCallProposal | None
    validation_errors: tuple[str, ...]
    result: MCPToolResult | None
    error: str | None


@dataclass(frozen=True, slots=True)
class StepResult(CanBeLogged):
    """The final outcome of one plan step."""

    step: PlanStep
    success: bool
    attempts: tuple[StepAttempt, ...]
    result: MCPToolResult | None = None

    @property
    def text(self) -> str:
        if self.result is None:
            return ""
        return self.result.text


@dataclass(frozen=True, slots=True)
class OrchestrationResult(CanBeLogged):
    """The final outcome of one orchestrated run."""

    success: bool
    answer: str
    plan: Plan | None
    step_results: tuple[StepResult, ...] = ()
    replans_used: int = 0
    run_id: str = ""
    stopped: bool = False
