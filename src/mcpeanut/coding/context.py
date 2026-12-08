"""Context builder for coding tasks.

Before each implementation step, the engine constructs a fresh,
task-specific context that contains only what is relevant to that
step: requirements, prior patches, findings, and related symbols.
The model should not have to carry the entire repository or every
previous interaction through the task — this keeps retrieval tight
and token-budget friendly on limited hardware.
"""

from __future__ import annotations

from typing import List

from .models import TaskState, PlanStep, InvestigationFinding


def build_task_context(task: TaskState, step: PlanStep) -> str:
    """Build a human-readable context string for a single plan step.

    The context includes:
      * original requirements (desired outcome, scope, constraints)
      * prior patches applied to this task
      * investigation findings relevant to the file(s) in `step.files`
      * any prior steps' results (simplified here as "prior")
    """
    lines = [
        f"Task {task.task_id}:",
        f"  Request: {task.request}",
        f"  Workspace: {task.workspace}",
        f"  Status: {task.status}",
        "",
        f"  Requirements:",
        f"    Desired outcome: {task.requirements.desired_outcome}",
        f"    Scope: {task.requirements.scope}",
        f"    Constraints: {', '.join(task.requirements.constraints) if task.requirements.constraints else 'none'}",
        f"    Acceptance criteria: {', '.join(task.requirements.acceptance_criteria) if task.requirements.acceptance_criteria else 'none'}",
        f"    Relevant files: {', '.join(task.requirements.relevant_files) if task.requirements.relevant_files else 'none'}",
        f"    Exclusions: {', '.join(task.requirements.exclusions) if task.requirements.exclusions else 'none'}",
        f"    Risks: {', '.join(task.requirements.risks) if task.requirements.risks else 'none'}",
        "",
        f"  Current plan steps:",
    ]

    for step_data in task.steps:
        lines.append(f"    Step {step_data.step_id}: {step_data.description}")
        if step_data.depends_on:
            lines.append(f"      Depends on: {', '.join(step_data.depends_on)}")
        if step_data.files:
            lines.append(f"      Files: {', '.join(step_data.files)}")
        if step_data.success_criteria:
            lines.append(f"      Success criteria: {', '.join(step_data.success_criteria)}")

    # Prior patches
    if task.patches:
        lines.append("  Patches applied:")
        for p in task.patches[:5]:  # cap at 5 recent
            lines.append(
                f"    - {p.patch_id} ({p.path}) on step {p.step_id}: {p.diff[:60]!r}"
            )

    # Findings
    if task.findings:
        lines.append("  Findings:")
        for f in task.findings[:5]:
            lines.append(
                f"    - {f.file_path} [{f.symbol}]: {f.detail[:60]!r}"
            )

    return "\n".join(lines)
