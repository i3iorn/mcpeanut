from abc import ABC, abstractmethod

from .record import FeedbackRecord


class FeedbackSink(ABC):
    @abstractmethod
    def submit(self, record: FeedbackRecord) -> None:
        raise NotImplementedError
