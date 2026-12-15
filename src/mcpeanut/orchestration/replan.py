from __future__ import annotations

from .context import RunContext
from .models import CircuitBreakerTripped
from .summarize import summarize_text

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

            text = summarize_text(result.text.strip(), max_chars=max_chars)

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

    # Sibling steps that failed in the same parallel round are recorded
    # in the context too; report them so the replan sees the whole batch,
    # not only the first failure that tripped the circuit breaker.
    other_failures = [
        result
        for result in context.all_results()
        if not result.success and result.step.step_id != exc.step.step_id
    ]
    if other_failures:
        lines.append("")
        lines.append("Other steps that failed in the same round:")
        for result in other_failures:
            errors = [
                attempt.error
                for attempt in result.attempts
                if attempt.error
            ]
            detail = "; ".join(errors[-2:]) if errors else "unknown error"
            lines.append(
                f"  Step '{result.step.step_id}' "
                f"({result.step.description!r}): {detail}"
            )

    return "\n".join(lines)
