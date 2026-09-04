from dataclasses import dataclass
from datetime import datetime
from typing import Tuple


@dataclass(frozen=True)
class Rating:
    value: int
    tags: list[str]
    context: str | None = None

    @classmethod
    def from_string(cls, s: str) -> 'Rating':
        vallue, *parts = s.split(' ')
        tags = [part for part in parts if part.startswith('#')]
        context = ' '.join(part for part in parts if not part.startswith('#')) or None
        return cls(int(vallue), tags, context)

@dataclass(frozen=True)
class FeedbackRecord:
    prompt: str
    answer: str
    rating: Rating
    timestamp: datetime
    model: str

    
