from __future__ import annotations

import sys
from typing import Optional

from .models import Plan, OrchestrationResult
from ..config import OrchestrationConfig
from ..feedback import FileFeedbackSink, FeedbackRecord, Rating
from peanut_logging import get_logger

_logger = get_logger("orchestration.gatekeeper")


class Gatekeeper:
    """
    Self-reinforcing gatekeeper for the orchestration pipeline.

    Evaluates plans (pre-execution) and answers (post-synthesis),
    triggers re-plan loops when confidence is low, and asks the
    user for feedback when uncertain.
    """

    def __init__(
        self,
        config: OrchestrationConfig,
        feedback_sink: Optional[FileFeedbackSink] = None,
        confidence_threshold: float = 0.75,
    ) -> None:
        self.config = config
        self.feedback_sink = feedback_sink
        self.threshold = confidence_threshold

    # --------------------------------------------------------
    # Confidence estimation
    # --------------------------------------------------------

    def _estimate_plan_confidence(self, plan: Plan) -> float:
        """Heuristic confidence based on plan structure."""
        if not plan or not plan.steps:
            return 0.0

        score = 1.0
        max_steps = self.config.max_plan_steps
        if len(plan.steps) > max_steps:
            score -= 0.3
        # Penalize overly complex dependency graphs
        total_deps = sum(len(s.depends_on) for s in plan.steps)
        score -= min(0.2, total_deps * 0.05)
        # Boost if descriptions are concrete
        concrete = sum(
            1 for s in plan.steps
            if s.description and len(s.description) > 10
        )
        score += 0.1 * (concrete / max(1, len(plan.steps)))
        return max(0.0, min(1.0, score))

    def _estimate_answer_confidence(self, result: OrchestrationResult) -> float:
        if result.stopped:
            return 0.3
        if not result.success:
            return 0.1
        if not result.answer or len(result.answer.strip()) < 5:
            return 0.4
        # Higher confidence if multiple steps succeeded
        step_successes = sum(
            1 for r in (result.step_results or []) if r and r.success
        )
        total_steps = len(result.step_results or [])
        ratio = step_successes / max(1, total_steps)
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
        reason = (
            f"Plan confidence {confidence:.2f} (threshold {self.threshold})"
        )
        if not proceed:
            reason += "; requesting feedback before execution."
        return proceed, confidence, reason

    def evaluate_answer(
        self,
        result: OrchestrationResult,
        user_request: str,
    ) -> tuple[bool, float, str]:
        """Returns (proceed, confidence, reason)."""
        confidence = self._estimate_answer_confidence(result)
        proceed = confidence >= self.threshold
        reason = (
            f"Answer confidence {confidence:.2f} (threshold {self.threshold})"
        )
        if not proceed:
            reason += "; requesting feedback before finalizing."
        return proceed, confidence, reason

    # --------------------------------------------------------
    # Feedback loop
    # --------------------------------------------------------

    def ask_feedback(
        self,
        reason: str,
        user_request: str,
        stage: str = "plan",
    ) -> bool:
        """Ask user for feedback when uncertain. Returns True to proceed/re-plan."""
        message = (
            f"[Gatekeeper] Uncertainty detected at {stage}: {reason}\n"
            f"Request: {user_request}\n"
            "Proceed? (y/n) "
        )
        # Log structured feedback request
        if self.feedback_sink:
            try:
                self.feedback_sink.submit(
                    FeedbackRecord(
                        prompt=user_request,
                        answer=f"Gatekeeper feedback request: {reason}",
                        timestamp=__import__("datetime").datetime.now(),
                        model="gatekeeper",
                        rating=Rating.from_string("3"),
                    )
                )
            except Exception:
                pass

        # Interactive blocking prompt (only when stdin is a real terminal)
        if not sys.stdin.isatty():
            return True
        try:
            response = input(message).strip().lower()
        except (EOFError, KeyboardInterrupt):
            response = "y"

        # Also publish to ntfy if configured (best-effort)
        # For simplicity, we rely on the interactive prompt.
        # A real integration would reach out to the session's response_sink.
        return response in ("y", "yes", "")

    def trigger_replan_loop(
        self,
        reason: str,
        user_request: str,
        session_context: Optional[str] = None,
    ) -> bool:
        """Self-reinforcing loop: ask user, then signal re-plan needed."""
        proceed = self.ask_feedback(reason, user_request, stage="replan")
        if proceed:
            _logger.info(
                "Gatekeeper allowed re-plan after feedback.",
                extra={"event": "gatekeeper_replan_approved", "reason": reason},
            )
        else:
            _logger.info(
                "Gatekeeper blocked re-plan; user declined.",
                extra={"event": "gatekeeper_replan_denied", "reason": reason},
            )
        return proceed
