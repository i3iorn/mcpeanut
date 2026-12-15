from __future__ import annotations

from typing import Optional

from .models import Plan, OrchestrationResult
from ..config import OrchestrationConfig
from peanut_logging import get_logger

_logger = get_logger("orchestration.gatekeeper")


class Gatekeeper:
    """Deterministic, non-interactive quality gate for the pipeline.

    Evaluates plans (pre-execution) and answers (post-synthesis) with
    cheap structural heuristics, then signals whether the orchestrator
    should spend a replan. It never blocks on stdin: background and
    non-TTY runs must not stall waiting for approval, and an automatic
    "yes" on non-TTY was not a real gate anyway. Decisions are logged
    and the replan budget is enforced by the orchestrator.
    """

    def __init__(
        self,
        config: OrchestrationConfig,
        confidence_threshold: Optional[float] = None,
    ) -> None:
        self.config = config
        self.threshold = (
            config.gatekeeper_confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )

    # --------------------------------------------------------
    # Confidence estimation
    # --------------------------------------------------------

    def _estimate_plan_confidence(self, plan: Plan) -> float:
        """Heuristic confidence based on plan structure."""

        if not plan or not plan.steps:
            return 0.0

        max_steps = self.config.max_plan_steps
        if len(plan.steps) > max_steps:
            return 0.0

        ids = {step.step_id for step in plan.steps}
        score = 1.0

        for step in plan.steps:
            if len(step.description.strip()) < 4:
                score -= 0.3
            if any(dep not in ids or dep == step.step_id for dep in step.depends_on):
                score -= 0.5

        return max(0.0, min(1.0, score))

    def _estimate_answer_confidence(self, result: OrchestrationResult) -> float:
        if result.stopped:
            return 0.3
        if not result.success:
            return 0.1
        if not result.answer or len(result.answer.strip()) < 5:
            return 0.4

        results = result.step_results or ()
        if not results:
            return 0.4

        step_successes = sum(1 for r in results if r and r.success)
        ratio = step_successes / max(1, len(results))
        return max(0.0, min(1.0, 0.5 + 0.5 * ratio))

    # --------------------------------------------------------
    # Evaluation gates
    # --------------------------------------------------------

    def evaluate_plan(
        self,
        plan: Plan,
        user_request: str,
        session_context: Optional[str] = None,
    ) -> tuple[bool, float, str]:
        """Returns (proceed, confidence, reason)."""

        confidence = self._estimate_plan_confidence(plan)
        proceed = confidence >= self.threshold
        reason = f"Plan confidence {confidence:.2f} (threshold {self.threshold})"
        return proceed, confidence, reason

    def evaluate_answer(
        self,
        result: OrchestrationResult,
        user_request: str,
    ) -> tuple[bool, float, str]:
        """Returns (proceed, confidence, reason)."""

        confidence = self._estimate_answer_confidence(result)
        proceed = confidence >= self.threshold
        reason = f"Answer confidence {confidence:.2f} (threshold {self.threshold})"
        return proceed, confidence, reason

    # --------------------------------------------------------
    # Replan policy
    # --------------------------------------------------------

    def trigger_replan_loop(
        self,
        reason: str,
        user_request: str,
        session_context: Optional[str] = None,
    ) -> bool:
        """Signal that a budgeted replan is appropriate.

        Kept as a separate policy hook so callers/tests can substitute
        a different approval rule (e.g. an async approval event) without
        touching the orchestrator. Never prompts the terminal.
        """

        _logger.info(
            "Gatekeeper allowed re-plan.",
            extra={"event": "gatekeeper_replan_approved", "reason": reason},
        )
        return True
