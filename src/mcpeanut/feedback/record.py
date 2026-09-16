from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any


class FeedbackTag(str, Enum):
    """Predefined tags for feedback ratings."""
    CORRECT = "#correct"
    INCORRECT = "#incorrect"
    PARTIAL = "#partial"
    UNCLEAR = "#unclear"
    IMPROVED = "#improved"
    OTHER = "#other"


@dataclass(frozen=True)
class Rating:
    value: int
    tags: list[str]
    context: str | None = None

    @classmethod
    def from_string(cls, s: str) -> Rating:
        value, *parts = s.split(' ')
        tags = [part for part in parts if part.startswith('#')]
        context = ' '.join(part for part in parts if not part.startswith('#')) or None
        return cls(int(value), tags, context)

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "tags": list(self.tags),
            "context": self.context,
        }


@dataclass(frozen=True)
class FeedbackRecord:
    prompt: str
    answer: str
    rating: Rating
    timestamp: datetime
    model: str

    def to_dict(self) -> dict[str, Any]:
        """
        Render this record as a JSON-safe dict.

        Plain `__dict__` isn't safe here: `rating` is a nested
        dataclass and `timestamp` is a datetime, neither of which
        `json.dumps` can serialize on its own.
        """

        return {
            "prompt": self.prompt,
            "answer": self.answer,
            "rating": self.rating.to_dict(),
            "timestamp": self.timestamp.isoformat(),
            "model": self.model,
        }
