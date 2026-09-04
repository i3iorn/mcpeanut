import json
from pathlib import Path

from .record import FeedbackRecord
from .sink import FeedbackSink


class FileFeedbackSink(FeedbackSink):
    def __init__(self, path: Path):
        self.path = path

    def submit(self, record: FeedbackRecord) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.__dict__) + "\n")
