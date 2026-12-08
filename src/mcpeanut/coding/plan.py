"""Deterministic plan construction for coding tasks.

The initial plan is derived deterministically from the task's
requirements: each relevant file becomes one inspection/update
step, and each acceptance criterion becomes one verification
step. Later, a model-driven planner can replace this default
without changing the plan data model.
"""

from __future__ import annotations

from typing import List

from .models import PlanStep, PlanStepError, TaskRequirements, validate_plan_steps


def build_plan(
    requirements: TaskRequirements,
    *,
    max_steps: int | None = None,
) -> List[PlanStep]:
    """Build a plan from a task's requirements.

    Steps are independent (no dependencies) unless the caller
    supplies a different plan. Raises PlanStepError if the
    derived plan exceeds max_steps (when given) or fails
    validation.
    """

    steps: List[PlanStep] = []

    for path in requirements.relevant_files:
        steps.append(
            PlanStep(
                step_id=f"step_{len(steps) + 1}",
                description=f"Inspect and update {path}",
                files=[path],
            )
        )

    for criterion in requirements.acceptance_criteria:
        steps.append(
            PlanStep(
                step_id=f"step_{len(steps) + 1}",
                description=f"Ensure {criterion}",
                success_criteria=[criterion],
            )
        )

    if max_steps is not None and len(steps) > max_steps:
        raise PlanStepError(
            f"Plan has {len(steps)} steps, exceeding max_steps={max_steps}."
        )

    validate_plan_steps(steps)
    return steps