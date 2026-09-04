from .record import FeedbackRecord


class FeedbackSink:
    def submit(self, record: FeedbackRecord) -> None:
        raise NotImplementedError
