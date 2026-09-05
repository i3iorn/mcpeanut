from __future__ import annotations

import json
from datetime import datetime

import pytest

from mcpeanut.feedback.file_sink import FileFeedbackSink
from mcpeanut.feedback.record import FeedbackRecord, Rating


def test_rating_from_string_parses_value_tags_and_context():

    rating = Rating.from_string("5 #useful liked the tone")

    assert rating.value == 5
    assert rating.tags == ["#useful"]
    assert rating.context == "liked the tone"


def test_rating_from_string_with_no_tags_or_context():

    rating = Rating.from_string("3")

    assert rating.value == 3
    assert rating.tags == []
    assert rating.context is None


def test_rating_from_string_rejects_a_non_numeric_value():

    with pytest.raises(ValueError):
        Rating.from_string("good #useful")


def test_rating_to_dict_is_json_serializable():

    rating = Rating.from_string("5 #useful liked it")

    assert json.dumps(rating.to_dict())


def test_feedback_record_to_dict_is_json_serializable():
    """This is the exact shape FileFeedbackSink.submit() writes;
    __dict__ alone would fail here since `rating` is a nested
    dataclass and `timestamp` a datetime — neither serializable by
    plain json.dumps."""

    record = FeedbackRecord(
        prompt="do the thing",
        answer="did the thing",
        rating=Rating(value=5, tags=["#useful"], context="great"),
        timestamp=datetime(2026, 1, 1, 12, 0, 0),
        model="m",
    )

    serialized = json.dumps(record.to_dict())
    restored = json.loads(serialized)

    assert restored["prompt"] == "do the thing"
    assert restored["rating"] == {"value": 5, "tags": ["#useful"], "context": "great"}
    assert restored["timestamp"] == "2026-01-01T12:00:00"


def test_file_feedback_sink_submit_does_not_raise(tmp_path):
    """Regression lock: submit() used to raise TypeError on every
    real submission (json.dumps can't handle a datetime or a
    nested Rating dataclass via bare __dict__)."""

    path = tmp_path / "feedback.log"
    sink = FileFeedbackSink(path)

    record = FeedbackRecord(
        prompt="do the thing",
        answer="did the thing",
        rating=Rating.from_string("5 #useful liked it"),
        timestamp=datetime(2026, 1, 1, 12, 0, 0),
        model="m",
    )

    sink.submit(record)

    lines = path.read_text().splitlines()
    assert len(lines) == 1

    saved = json.loads(lines[0])
    assert saved["prompt"] == "do the thing"
    assert saved["rating"]["value"] == 5


def test_file_feedback_sink_appends_multiple_records(tmp_path):

    path = tmp_path / "feedback.log"
    sink = FileFeedbackSink(path)

    for i in range(3):
        sink.submit(
            FeedbackRecord(
                prompt=f"prompt {i}",
                answer=f"answer {i}",
                rating=Rating(value=i, tags=[], context=None),
                timestamp=datetime(2026, 1, 1, 12, 0, 0),
                model="m",
            )
        )

    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["prompt"] for line in lines] == ["prompt 0", "prompt 1", "prompt 2"]
