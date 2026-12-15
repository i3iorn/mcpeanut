"""Context builder for coding tasks.

Before each implementation step, the engine constructs a fresh,
task-specific context that contains only what is relevant to that
step: requirements, prior patches, findings, and related symbols.
The model should not have to carry the entire repository or every
previous interaction through the task — this keeps retrieval tight
and token-budget friendly on limited hardware.
"""

from __future__ import annotations


from .models import TaskState, PlanStep


def _clip(value: object, limit: int) -> str:
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def build_task_context(
    task: TaskState,
    step: PlanStep,
    *,
    max_chars: int = 6000,
) -> str:
    """Build a human-readable context string for a single plan step.

    The context includes:
      * original requirements (desired outcome, scope, constraints)
      * prior patches applied to this task
      * investigation findings relevant to the file(s) in `step.files`
      * any prior steps' results (simplified here as "prior")

    Every field is clipped and the total is capped so small local
    models with tight context windows are not handed an oversized
    prompt before they even see the step instruction.
    """

    def joined(values) -> str:
        return ", ".join(str(item) for item in values) if values else "none"

    lines = [
        f"Task {task.task_id}:",
        f"  Request: {_clip(task.request, 600)}",
        f"  Workspace: {task.workspace}",
        f"  Status: {task.status}",
        "",
        "  Requirements:",
        f"    Desired outcome: {_clip(task.requirements.desired_outcome, 400)}",
        f"    Scope: {_clip(task.requirements.scope, 200)}",
        f"    Constraints: {_clip(joined(task.requirements.constraints), 300)}",
        f"    Acceptance criteria: {_clip(joined(task.requirements.acceptance_criteria), 300)}",
        f"    Relevant files: {_clip(joined(task.requirements.relevant_files), 300)}",
        f"    Exclusions: {_clip(joined(task.requirements.exclusions), 200)}",
        f"    Risks: {_clip(joined(task.requirements.risks), 200)}",
        "",
        "  Current plan steps:",
    ]

    for step_data in task.steps:
        lines.append(
            f"    Step {step_data.step_id}: {_clip(step_data.description, 240)}"
        )
        if step_data.depends_on:
            lines.append(
                f"      Depends on: {_clip(joined(step_data.depends_on), 160)}"
            )
        if step_data.files:
            lines.append(
                f"      Files: {_clip(joined(step_data.files), 240)}"
            )
        if step_data.success_criteria:
            lines.append(
                "      Success criteria: "
                f"{_clip(joined(step_data.success_criteria), 240)}"
            )

    # Prior patches
    if task.patches:
        lines.append("  Patches applied:")
        for p in task.patches[:5]:  # cap at 5 recent
            lines.append(
                f"    - {p.patch_id} ({p.path}) on step {p.step_id}: "
                f"{_clip(p.diff, 160)!r}"
            )

    # Findings
    if task.findings:
        lines.append("  Findings:")
        for f in task.findings[:5]:
            lines.append(
                f"    - {f.file_path} [{f.symbol}]: "
                f"{_clip(f.detail, 240)!r}"
            )

    rendered = "\n".join(lines)
    if max_chars > 0 and len(rendered) > max_chars:
        rendered = (
            rendered[: max(0, max_chars - 40)].rstrip()
            + "\n... [context truncated]"
        )
    return rendered
