"""Phase D: TaskStateStore thread-safety + atomicity locks.

The daemon shares one store between IPC handler threads and task
worker threads. These tests pin: (1) no errors/lost writes under
concurrent use, (2) save_task is all-or-nothing.
"""

from __future__ import annotations

import threading

import pytest

from mcpeanut.coding.models import (
    InvestigationFinding,
    PatchRecord,
    PlanStep,
    TaskRequirements,
    TaskState,
    TaskStatus,
)
from mcpeanut.coding.state import TaskStateStore


def _make_task(task_id: str, *, status: str = TaskStatus.PENDING) -> TaskState:
    return TaskState(
        task_id=task_id,
        request="do the thing",
        workspace=".",
        requirements=TaskRequirements(desired_outcome="done", scope="repo"),
        status=status,
        steps=[PlanStep(step_id="s1", description="step one")],
    )


def test_concurrent_writers_and_readers_on_one_store(tmp_path):
    store = TaskStateStore(tmp_path / "coding.db")
    errors: list[BaseException] = []
    thread_count = 8
    iterations = 25

    def worker(n: int) -> None:
        task_id = f"task-{n}"
        try:
            store.create_task(_make_task(task_id))
            for i in range(iterations):
                task = store.load_task(task_id)
                assert task is not None
                task.patches.append(
                    PatchRecord(
                        patch_id=f"p{n}-{i}",
                        path="a.py",
                        diff="@@ -1 +1 @@\n-x\n+y\n",
                        step_id="s1",
                        applied_at=float(i),
                    )
                )
                store.save_task(task)
                store.add_finding(
                    task_id,
                    InvestigationFinding(
                        file_path="a.py", symbol="f", detail=f"finding {i}"
                    ),
                )
                assert task_id in store.list_tasks()
                assert store.load_validations(task_id) == []
        except BaseException as exc:  # noqa: BLE001 - collected for assert
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(thread_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    try:
        assert errors == []
        for n in range(thread_count):
            task = store.load_task(f"task-{n}")
            assert task is not None
            # Every serialized save appended exactly one patch.
            assert len(task.patches) == iterations
            assert len(task.findings) == iterations
    finally:
        store.close()


def test_failed_save_task_rolls_back_everything(tmp_path):
    store = TaskStateStore(tmp_path / "coding.db")
    try:
        store.create_task(_make_task("task-1"))

        task = store.load_task("task-1")
        assert task is not None
        task.status = TaskStatus.COMPLETED
        task.patches.append(
            PatchRecord(
                patch_id="p1",
                path="a.py",
                diff="@@ -1 +1 @@\n-x\n+y\n",
                step_id="s1",
                applied_at=1.0,
            )
        )
        # Malformed version entry: _save_version_ids raises KeyError
        # after the task/step/patch upserts have executed.
        task._version_ids.append({"step_id": "s1", "version_id": "v1"})

        with pytest.raises(KeyError):
            store.save_task(task)

        reloaded = store.load_task("task-1")
        assert reloaded is not None
        # Nothing from the failed save leaked through.
        assert reloaded.status == TaskStatus.PENDING
        assert reloaded.patches == []
    finally:
        store.close()


def test_create_task_persists_children(tmp_path):
    store = TaskStateStore(tmp_path / "coding.db")
    try:
        task = _make_task("task-children")
        task.patches.append(
            PatchRecord(
                patch_id="p-child",
                path="a.py",
                diff="@@ -1 +1 @@\n-x\n+y\n",
                step_id="s1",
                applied_at=1.0,
            )
        )
        task.findings.append(
            InvestigationFinding(file_path="a.py", symbol="f", detail="note")
        )
        store.create_task(task)

        loaded = store.load_task("task-children")
        assert loaded is not None
        assert [s.step_id for s in loaded.steps] == ["s1"]
        assert [p.patch_id for p in loaded.patches] == ["p-child"]
        assert len(loaded.findings) == 1
    finally:
        store.close()


def test_requirements_roundtrip_from_storage_not_reextracted(tmp_path):
    store = TaskStateStore(tmp_path / "coding.db")
    try:
        task = _make_task("task-req")
        task.requirements = TaskRequirements(
            desired_outcome="custom outcome",
            scope="custom scope",
            constraints=["must x"],
        )
        store.create_task(task)

        loaded = store.load_task("task-req")
        assert loaded is not None
        # Re-extraction from "do the thing" would lose all of these.
        assert loaded.requirements.desired_outcome == "custom outcome"
        assert loaded.requirements.scope == "custom scope"
        assert loaded.requirements.constraints == ["must x"]
    finally:
        store.close()


def test_legacy_db_without_requirements_column_migrates_with_fallback(tmp_path):
    import sqlite3

    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE tasks (task_id TEXT PRIMARY KEY, request TEXT NOT NULL,"
        " workspace TEXT NOT NULL, status TEXT NOT NULL,"
        " created_at REAL NOT NULL, updated_at REAL NOT NULL)"
    )
    conn.execute(
        "INSERT INTO tasks VALUES (?, ?, ?, ?, ?, ?)",
        ("legacy-1", "fix the bug", ".", "completed", 1.0, 2.0),
    )
    conn.commit()
    conn.close()

    store = TaskStateStore(db_path)
    try:
        columns = {
            row[1] for row in store._conn.execute("PRAGMA table_info(tasks)")
        }
        assert "requirements" in columns

        loaded = store.load_task("legacy-1")
        assert loaded is not None
        # Empty stored column -> historical re-extraction fallback.
        assert loaded.requirements.desired_outcome == "fix the bug"
    finally:
        store.close()
