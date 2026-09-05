import json
from pathlib import Path

from .record import FeedbackRecord
from .sink import FeedbackSink


class FileFeedbackSink(FeedbackSink):
    def __init__(self, path: Path):
        self.path = path

    def submit(self, record: FeedbackRecord) -> None:
        # record.__dict__ is not JSON-safe on its own: `rating` is
        # a nested dataclass and `timestamp` is a datetime.
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
