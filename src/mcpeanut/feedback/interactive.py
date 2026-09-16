from __future__ import annotations

import datetime
import os
from pathlib import Path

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

    try:
        print("\n[Feedback Mode] Rate this model response (or press Ctrl+C to skip):")
        print("Tags available:")
        for tag in FeedbackTag:
            print(f"  {tag.value}")

        rating_input = input("Rating (number followed by optional tags, e.g. '5 #correct'):").strip()
        if not rating_input:
            return

        rating = Rating.from_string(rating_input)
        # Ensure tags come from the enum if they match predefined names.
        # If no tags provided, default to nothing (empty tags list is fine).
        # We don't enforce enum membership — user may add custom tags.

        record = FeedbackRecord(
            prompt=prompt,
            answer=answer,
            rating=rating,
            timestamp=datetime.datetime.now(),
            model=model,
        )
        sink.submit(record)
        print(f"Feedback saved (rating={rating.value}, tags={rating.tags}).")
    except (EOFError, KeyboardInterrupt):
        # Non-terminal or interrupted — skip silently.
        pass
