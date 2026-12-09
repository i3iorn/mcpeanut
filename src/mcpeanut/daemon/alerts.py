"""Disturbance classification and alerting for the mcpeanut daemon.

When the watcher detects a file change, or the scheduler re-validates
a task, this module classifies the result:

- diff mismatch: landed diff != claimed LLM diff
- round-trip failure: claimed diff doesn't reproduce the modified file
- accuracy check failure: success criteria, citation grounding, scope,
  AST semantic, symbol resolution, or lint/typecheck failures

Disturbances are logged to the JSONL log (via `get_logger` with
structured `extra` fields) and optionally published to an ntfy topic
for push notifications.
"""

from __future__ import annotations

from typing import Optional

from mcpeanut.logging import get_logger
from mcpeanut.validation import (
    AccuracyReport,
    DiffValidationResult,
)

_logger = get_logger(__name__)

DEFAULT_NTFY_SERVER = "https://ntfy.sh"


class DisturbanceAlerter:
    """Classifies and reports disturbances detected by the daemon.

    Parameters
    ----------
    ntfy_topic:
        Optional ntfy topic to publish disturbance alerts to.
        Best-effort: failures are logged, not raised.
    ntfy_server:
        ntfy server base URL (default: https://ntfy.sh).
    """

    def __init__(
        self,
        *,
        ntfy_topic: Optional[str] = None,
        ntfy_server: str = DEFAULT_NTFY_SERVER,
    ) -> None:
        self.ntfy_topic = ntfy_topic
        self.ntfy_server = ntfy_server.rstrip("/")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def report_validation_result(
        self,
        *,
        task_id: str,
        result: DiffValidationResult,
    ) -> None:
        """Classify and report a single patch validation result."""
        if result.matched and result.round_trip_ok:
            return  # No disturbance.

        if not result.matched:
            self._report(
                task_id=task_id,
                kind="diff-mismatch",
                path=result.path,
                detail=result.message,
                claimed=result.claimed_diff,
                actual=result.actual_diff,
            )
        elif not result.round_trip_ok:
            self._report(
                task_id=task_id,
                kind="round-trip-failure",
                path=result.path,
                detail=(
                    "claimed diff does not reproduce the modified file"
                ),
                claimed=result.claimed_diff,
            )

    def report_accuracy_report(
        self,
        *,
        task_id: str,
        step_id: str,
        report: AccuracyReport,
    ) -> None:
        """Classify and report accuracy check failures."""
        if report.passed:
            return  # No disturbance.

        for failure in report.failures:
            self._report(
                task_id=task_id,
                kind=f"accuracy-{failure.checker}",
                path=getattr(failure, "path", None),
                step_id=step_id,
                detail=failure.detail,
            )

    def report_regression(
        self,
        *,
        task_id: str,
        detail: str,
    ) -> None:
        """Report a test regression (tests passed before, failed after)."""
        self._report(
            task_id=task_id,
            kind="regression",
            detail=detail,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _report(
        self,
        *,
        task_id: str,
        kind: str,
        detail: str,
        path: Optional[str] = None,
        step_id: Optional[str] = None,
        claimed: Optional[str] = None,
        actual: Optional[str] = None,
    ) -> None:
        """Log a disturbance to JSONL and optionally to ntfy."""
        _logger.warning(
            "disturbance detected",
            extra={
                "event": "disturbance",
                "task_id": task_id,
                "kind": kind,
                "step_id": step_id,
                "path": path,
                "detail": detail,
                "claimed": claimed,
                "actual": actual,
            },
        )
        self._publish_ntfy(kind=kind, task_id=task_id, detail=detail, path=path)

    def _publish_ntfy(
        self,
        *,
        kind: str,
        task_id: str,
        detail: str,
        path: Optional[str] = None,
    ) -> None:
        """Best-effort ntfy push notification."""
        if not self.ntfy_topic:
            return

        import urllib.error
        import urllib.request

        title = f"mcpeanut disturbance: {kind}"
        message = f"Task {task_id}: {detail}"
        if path:
            message += f"\nFile: {path}"

        url = f"{self.ntfy_server}/{self.ntfy_topic}"
        headers = {
            "Content-Type": "text/plain; charset=utf-8",
            "Title": title,
            "Priority": "high",
        }

        request = urllib.request.Request(
            url,
            data=message.encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=10.0):
                pass
        except (urllib.error.URLError, OSError) as exc:
            _logger.warning(
                "Failed to publish disturbance to ntfy.",
                extra={
                    "event": "ntfy_publish_failed",
                    "topic": self.ntfy_topic,
                    "error": str(exc),
                },
            )
