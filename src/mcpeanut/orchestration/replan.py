from __future__ import annotations

from .context import RunContext
from .models import CircuitBreakerTripped

def build_replan_context(
    exc: CircuitBreakerTripped,
    context: RunContext,
    *,
    max_chars: int,
) -> str:
    """
    Summarize a tripped step for the planner's replan prompt.

    Two things the previous single-line version threw away, both
    of which matter to a model trying to avoid repeating the same
    mistake: every attempt's error (not just the last one — a step
    that tried the wrong tool, then bad arguments, then hit a real
    execution error looks very different from one that failed the
    same way three times), and the output of steps that already
    succeeded (by the time a CircuitBreakerTripped is raised,
    `context` already holds every result from the failed round —
    see _run_plan_to_completion). Without the latter, replanning
    is blind to confirmed-good work and may redo it or contradict
    it.
    """

    lines: list[str] = []

    completed = [result for result in context.all_results() if result.success]

    if completed:

        lines.append("Already completed successfully:")

        for result in completed:

            text = result.text.strip()

            if len(text) > max_chars:
                text = text[:max_chars] + "... (truncated)"

            lines.append(
                f"- {result.step.description}: {text or '(no output)'}"
            )

        lines.append("")

    lines.append(
        f"Step '{exc.step.step_id}' ({exc.step.description!r}) failed "
        f"after {len(exc.attempts)} attempt(s):"
    )

    if exc.attempts:

        for attempt in exc.attempts:
            reason = attempt.error or "unknown error"
            lines.append(f"  Attempt {attempt.attempt_number}: {reason}")

    else:
        lines.append("  (no attempts were recorded)")

    return "\n".join(lines)
