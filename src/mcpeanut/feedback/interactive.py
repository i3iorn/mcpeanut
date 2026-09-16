from __future__ import annotations

import datetime
import os
from pathlib import Path

from mcpeanut.output import output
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
) -> None:
    """Pause and collect interactive feedback after a model call."""
    if not _is_feedback_enabled():
        return

    sink = sink or _default_sink()

    tags = ", ".join(t.value for t in FeedbackTag)

    try:
        output.status("---")
        output.status("[Feedback] Rate this response:")
        output.status(f"Response: {answer[:200]}")
        if len(answer) > 200:
            output.status("(truncated)")
        output.status(f"Tags: {tags}")
        output.status("Example: 5 #correct #partial")
        output.status("(Press Ctrl+C or leave blank to skip)")
        output.status("---")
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
        )
        sink.submit(record)
        output.success(f"Feedback saved (rating={rating.value}, tags={rating.tags}).")
    except (EOFError, KeyboardInterrupt):
        # Non-terminal or interrupted — skip silently.
        pass
