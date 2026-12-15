from __future__ import annotations

import datetime
import os
from pathlib import Path

from mcpeanut.console.output import output
from .record import FeedbackRecord, Rating, FeedbackTag
from .file_sink import FileFeedbackSink


def _is_feedback_enabled() -> bool:
    return os.environ.get("MCPEANUT_FEEDBACK_MODE", "").lower() == "enabled"


def _default_sink() -> FileFeedbackSink:
    return FileFeedbackSink(Path.cwd() / "feedback.log")


def ask_feedback(
    prompt: str,
    answer: str,
    model: str,
    sink: FileFeedbackSink | None = None,
    spinner: object | None = None,
    *,
    run_id: str = "",
    role: str = "",
    provider: str = "",
    outcome: str = "",
    source: str = "interactive",
) -> None:
    """Pause and collect interactive feedback after a model call."""
    if not _is_feedback_enabled():
        return

    # No TTY means there is nobody to type feedback; skip silently
    # so a background daemon never blocks waiting for input.
    if not output.is_tty:
        return

    sink = sink or _default_sink()

    try:
        if spinner is not None:
            try:
                spinner.stop()
            except Exception:
                pass
        # Show the full model response being rated.
        output.status("Response:")
        for line in answer.splitlines():
            output.status(f"  {line}")
        rating_input = input(output.feedback_prompt(tags=[t.value for t in FeedbackTag])).strip()
        if not rating_input:
            return

        rating = Rating.from_string(rating_input)

        record = FeedbackRecord(
            prompt=prompt,
            answer=answer,
            rating=rating,
            timestamp=datetime.datetime.now(),
            model=model,
            run_id=run_id,
            role=role,
            provider=provider,
            outcome=outcome,
            source=source,
        )
        sink.submit(record)
        output.success(f"Feedback saved (rating={rating.value}, tags={rating.tags}).")
        if spinner is not None:
            try:
                spinner.start()
            except Exception:
                pass
    except (EOFError, KeyboardInterrupt):
        # Non-terminal or interrupted — skip silently.
        pass
