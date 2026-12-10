import json
from pathlib import Path

from .record import FeedbackRecord
from .sink import FeedbackSink
from peanut_logging import get_logger

_logger = get_logger("feedback.file_sink")


class FileFeedbackSink(FeedbackSink):
    def __init__(self, path: Path):
        self.path = path

    def submit(self, record: FeedbackRecord) -> None:
        import os

        # Restrict file permissions to owner only.
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

        # record.__dict__ is not JSON-safe on its own: `rating` is
        # a nested dataclass and `timestamp` is a datetime.
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

        # Restrict file permissions after creation/update.
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

        _logger.info(
            "Feedback recorded.",
            extra={
                "event": "feedback_submitted",
                "path": str(self.path),
                "rating": record.rating.value,
            },
        )
