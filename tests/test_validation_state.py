"""Tests for validation result persistence in TaskStateStore."""

from __future__ import annotations

from mcpeanut.coding import TaskStateStore
from mcpeanut.validation import DiffValidationResult


def test_validation_persistence_round_trip(tmp_path):
    store = TaskStateStore(tmp_path / "db.sqlite")
    try:
        result = DiffValidationResult(
            patch_id="p1",
            step_id="s1",
            path="a.py",
            matched=True,
            actual_diff="+x = 2\n",
            claimed_diff="+x = 2\n",
            round_trip_ok=True,
            message="applied diff matches claimed diff for a.py",
        )
        store.save_validation("task_1", result)

        loaded = store.load_validations("task_1")
        assert len(loaded) == 1
        loaded = loaded[0]
        assert loaded.patch_id == "p1"
        assert loaded.step_id == "s1"
        assert loaded.path == "a.py"
        assert loaded.matched is True
        assert loaded.round_trip_ok is True
        assert loaded.actual_diff == "+x = 2\n"
        assert loaded.claimed_diff == "+x = 2\n"
        assert loaded.message == "applied diff matches claimed diff for a.py"
    finally:
        store.close()


def test_load_validations_empty_for_unknown_task(tmp_path):
    store = TaskStateStore(tmp_path / "db.sqlite")
    try:
        assert store.load_validations("no-such-task") == []
    finally:
        store.close()


def test_multiple_validations_are_retained(tmp_path):
    store = TaskStateStore(tmp_path / "db.sqlite")
    try:
        store.save_validation(
            "task_1",
            DiffValidationResult(
                patch_id="p1", step_id="s1", path="a.py",
                matched=True, actual_diff="", claimed_diff="",
                round_trip_ok=False, message="ok",
            ),
        )
        store.save_validation(
            "task_1",
            DiffValidationResult(
                patch_id="p2", step_id="s2", path="b.py",
                matched=False, actual_diff="+y\n", claimed_diff="+z\n",
                round_trip_ok=False, message="mismatch",
            ),
        )
        loaded = store.load_validations("task_1")
        assert len(loaded) == 2
        assert [r.path for r in loaded] == ["a.py", "b.py"]
        assert [r.matched for r in loaded] == [True, False]
    finally:
        store.close()
