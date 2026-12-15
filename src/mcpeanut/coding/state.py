"""Persistent task state store.

Task state is stored in a single SQLite database, so a task can be
resumed after a restart, a model failure, or an interrupted run.
The store maps the in-memory models to rows:

- tasks (task_id, request, workspace, status, timestamps)
- task_steps (task_id, step_id, description, depends_on, files,
  success_criteria)
- task_patches (patch_id, task_id, path, diff, step_id, applied_at)
- task_findings (finding_id, task_id, file_path, symbol, detail)

The store owns the connection; callers must call `close()`
when done. All writes go through explicit methods — there are no
implicit commits or global state.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from mcpeanut.validation import DiffValidationResult

from .models import (
    InvestigationFinding,
    PatchRecord,
    PlanStep,
    TaskRequirements,
    TaskState,
)


SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    request TEXT NOT NULL,
    workspace TEXT NOT NULL,
    status TEXT NOT NULL,
    requirements TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS task_steps (
    task_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    description TEXT NOT NULL,
    depends_on TEXT NOT NULL,
    files TEXT NOT NULL,
    success_criteria TEXT NOT NULL,
    PRIMARY KEY (task_id, step_id)
);

CREATE TABLE IF NOT EXISTS task_patches (
    patch_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    path TEXT NOT NULL,
    diff TEXT NOT NULL,
    step_id TEXT NOT NULL,
    applied_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS task_findings (
    finding_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    symbol TEXT NOT NULL,
    detail TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS task_validations (
    validation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    patch_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    path TEXT NOT NULL,
    matched INTEGER NOT NULL,
    round_trip_ok INTEGER NOT NULL,
    actual_diff TEXT NOT NULL,
    claimed_diff TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS task_version_ids (
    task_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    version_id TEXT NOT NULL,
    files TEXT NOT NULL,
    PRIMARY KEY (task_id, step_id)
);

CREATE TABLE IF NOT EXISTS task_completed_steps (
    task_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    PRIMARY KEY (task_id, step_id)
);
"""


def _json_list(values: List) -> str:
    """Serialize a list to a JSON string for SQLite storage."""

    return json.dumps(list(values))


def _json_list_back(text: str) -> List:
    """Parse a JSON list from SQLite storage."""

    value = json.loads(text) if text else []
    return list(value)


_REQUIREMENT_FIELDS = (
    "desired_outcome",
    "scope",
    "constraints",
    "acceptance_criteria",
    "relevant_files",
    "exclusions",
    "risks",
)


def _requirements_to_json(requirements: TaskRequirements) -> str:
    return json.dumps({f: getattr(requirements, f) for f in _REQUIREMENT_FIELDS})


def _requirements_from_json(text: str, request: str) -> TaskRequirements:
    """Rebuild stored requirements, falling back to re-extraction.

    Rows written before requirements were persisted have an empty
    column; for those (and unreadable JSON) we re-derive from the
    request text, matching the historical load behaviour.
    """
    if text:
        try:
            data = json.loads(text)
        except (TypeError, ValueError):
            data = None
        if isinstance(data, dict):
            return TaskRequirements(
                **{f: data.get(f, "" if f in ("desired_outcome", "scope") else [])
                   for f in _REQUIREMENT_FIELDS}
            )
    from .requirements import extract_requirements

    return extract_requirements(request)


class TaskStateStore:
    """SQLite-backed persistence for coding task state.

    Thread-safe: a single connection serialized behind an
    :class:`threading.RLock` (Phase D). The daemon serves IPC on
    handler threads while worker threads run tasks; every public
    method takes the lock, and multi-statement writes
    (:meth:`save_task`) commit once or roll back entirely.

    Usage::

        store = TaskStateStore(db_path)
        task = store.create_task(TaskState(...))
        store.close()
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(SCHEMA)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """Add columns missing from databases created by older versions."""
        columns = {
            row[1] for row in self._conn.execute("PRAGMA table_info(tasks)")
        }
        if columns and "requirements" not in columns:
            self._conn.execute(
                "ALTER TABLE tasks ADD COLUMN requirements TEXT NOT NULL DEFAULT ''"
            )

    # =====================================================
    # Task lifecycle
    # =====================================================

    def create_task(self, task: TaskState) -> TaskState:
        """Create and persist a new task, including steps/patches/findings.

        Atomic (one transaction, like :meth:`save_task`); raises
        ``sqlite3.IntegrityError`` if the task id already exists.
        """
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT INTO tasks (task_id, request, workspace, status,"
                    " requirements, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        task.task_id,
                        task.request,
                        task.workspace,
                        task.status,
                        _requirements_to_json(task.requirements),
                        task.created_at,
                        task.updated_at,
                    ),
                )
                self._save_steps(task)
                self._save_patches(task)
                self._save_findings(task)
                self._save_version_ids(task)
                self._save_completed_steps(task)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return task

    def save_task(self, task: TaskState) -> TaskState:
        """Persist an updated task state (steps, patches, findings).

        Atomic: all upserts run in one transaction under the store
        lock; any failure rolls the whole save back, so the database
        never holds a half-written task.
        """
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT INTO tasks (task_id, request, workspace, status,"
                    " requirements, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT(task_id) DO UPDATE SET"
                    " request=excluded.request, workspace=excluded.workspace,"
                    " status=excluded.status,"
                    " requirements=excluded.requirements,"
                    " updated_at=excluded.updated_at",
                    (
                        task.task_id,
                        task.request,
                        task.workspace,
                        task.status,
                        _requirements_to_json(task.requirements),
                        task.created_at,
                        task.updated_at,
                    ),
                )
                self._save_steps(task)
                self._save_patches(task)
                self._save_findings(task)
                self._save_version_ids(task)
                self._save_completed_steps(task)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return task

    def load_task(self, task_id: str) -> Optional[TaskState]:
        """Load a task by id, or None if it does not exist."""
        with self._lock:
            row = self._conn.execute(
                "SELECT task_id, request, workspace, status,"
                " requirements, created_at, updated_at FROM tasks"
                " WHERE task_id = ?",
                (task_id,),
            ).fetchone()

            if row is None:
                return None

            requirements = _requirements_from_json(row[4], row[1])
            steps = self._load_steps(task_id)
            patches = self._load_patches(task_id)
            findings = self._load_findings(task_id)
            version_ids = self._load_version_ids(task_id)
            completed_step_ids = self._load_completed_steps(task_id)

            return TaskState(
                task_id=row[0],
                request=row[1],
                workspace=row[2],
                status=row[3],
                requirements=requirements,
                steps=steps,
                patches=patches,
                findings=findings,
                created_at=row[5],
                updated_at=row[6],
                completed_step_ids=completed_step_ids,
                _version_ids=version_ids,
            )

    def get_task(self, task_id: str) -> Optional[TaskState]:
        """Alias of load_task for discoverability."""

        return self.load_task(task_id)

    def list_tasks(self) -> list[str]:
        """List all task ids in the store, newest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT task_id FROM tasks ORDER BY updated_at DESC"
            ).fetchall()
        return [row[0] for row in rows]

    # =====================================================
    # Step, patch, finding updates
    # =====================================================

    def _insert_step(self, task_id: str, step: PlanStep) -> None:
        """Upsert one plan step without committing (caller owns the txn)."""
        self._conn.execute(
            "INSERT INTO task_steps (task_id, step_id, description,"
            " depends_on, files, success_criteria)"
            " VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(task_id, step_id) DO UPDATE SET"
            " description=excluded.description,"
            " depends_on=excluded.depends_on,"
            " files=excluded.files,"
            " success_criteria=excluded.success_criteria",
            (
                task_id,
                step.step_id,
                step.description,
                _json_list(step.depends_on),
                _json_list(step.files),
                _json_list(step.success_criteria),
            ),
        )

    def save_step(self, task_id: str, step: PlanStep) -> None:
        """Persist or update one plan step."""
        with self._lock:
            self._insert_step(task_id, step)
            self._conn.commit()

    def _insert_patch(self, task_id: str, patch: PatchRecord) -> None:
        """Upsert one patch record without committing (caller owns the txn)."""
        self._conn.execute(
            "INSERT INTO task_patches (patch_id, task_id, path, diff,"
            " step_id, applied_at)"
            " VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(patch_id) DO UPDATE SET"
            " task_id=excluded.task_id,"
            " path=excluded.path, diff=excluded.diff,"
            " step_id=excluded.step_id, applied_at=excluded.applied_at",
            (
                patch.patch_id,
                task_id,
                patch.path,
                patch.diff,
                patch.step_id,
                patch.applied_at,
            ),
        )

    def save_patch(self, task_id: str, patch: PatchRecord) -> None:
        """Persist or update one patch record."""
        with self._lock:
            self._insert_patch(task_id, patch)
            self._conn.commit()

    def _insert_finding(self, task_id: str, finding: InvestigationFinding) -> None:
        """Append one finding without committing (caller owns the txn)."""
        self._conn.execute(
            "INSERT INTO task_findings (task_id, file_path, symbol, detail)"
            " VALUES (?, ?, ?, ?)",
            (task_id, finding.file_path, finding.symbol, finding.detail),
        )

    def add_finding(self, task_id: str, finding: InvestigationFinding) -> None:
        """Append one investigation finding."""
        with self._lock:
            self._insert_finding(task_id, finding)
            self._conn.commit()

    def save_validation(self, task_id: str, result: DiffValidationResult) -> None:
        """Persist one :class:`DiffValidationResult` for a task."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO task_validations (task_id, patch_id, step_id, path,"
                " matched, round_trip_ok, actual_diff, claimed_diff, message,"
                " created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    task_id,
                    result.patch_id,
                    result.step_id,
                    result.path,
                    int(result.matched),
                    int(result.round_trip_ok),
                    result.actual_diff,
                    result.claimed_diff,
                    result.message,
                    time.time(),
                ),
            )
            self._conn.commit()

    def load_validations(self, task_id: str) -> List[DiffValidationResult]:
        """Load all persisted validation results for a task, oldest first."""
        from mcpeanut.validation import DiffValidationResult

        with self._lock:
            rows = self._conn.execute(
                "SELECT patch_id, step_id, path, matched, round_trip_ok,"
                " actual_diff, claimed_diff, message FROM task_validations"
                " WHERE task_id = ? ORDER BY validation_id",
                (task_id,),
            ).fetchall()

        return [
            DiffValidationResult(
                patch_id=row[0],
                step_id=row[1],
                path=row[2],
                matched=bool(row[3]),
                actual_diff=row[5],
                claimed_diff=row[6],
                round_trip_ok=bool(row[4]),
                message=row[7],
            )
            for row in rows
        ]

    def close(self) -> None:
        """Close the SQLite connection (serialized like every other op)."""
        with self._lock:
            self._conn.close()

    # =====================================================
    # Loading helpers
    # =====================================================

    def _load_steps(self, task_id: str) -> List[PlanStep]:
        rows = self._conn.execute(
            "SELECT step_id, description, depends_on, files,"
            " success_criteria FROM task_steps WHERE task_id = ?",
            (task_id,),
        ).fetchall()

        return [
            PlanStep(
                step_id=row[0],
                description=row[1],
                depends_on=_json_list_back(row[2]),
                files=_json_list_back(row[3]),
                success_criteria=_json_list_back(row[4]),
            )
            for row in rows
        ]

    def _load_patches(self, task_id: str) -> List[PatchRecord]:
        rows = self._conn.execute(
            "SELECT patch_id, path, diff, step_id, applied_at"
            " FROM task_patches WHERE task_id = ?",
            (task_id,),
        ).fetchall()

        return [
            PatchRecord(
                patch_id=row[0],
                path=row[1],
                diff=row[2],
                step_id=row[3],
                applied_at=row[4],
            )
            for row in rows
        ]

    def _load_findings(self, task_id: str) -> List[InvestigationFinding]:
        rows = self._conn.execute(
            "SELECT file_path, symbol, detail FROM task_findings"
            " WHERE task_id = ? ORDER BY finding_id",
            (task_id,),
        ).fetchall()

        return [
            InvestigationFinding(file_path=row[0], symbol=row[1], detail=row[2])
            for row in rows
        ]

    def _load_version_ids(self, task_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT step_id, version_id, files FROM task_version_ids"
            " WHERE task_id = ? ORDER BY step_id",
            (task_id,),
        ).fetchall()

        return [
            {"step_id": row[0], "version_id": row[1], "files": _json_list_back(row[2])}
            for row in rows
        ]

    def _load_completed_steps(self, task_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT step_id FROM task_completed_steps"
            " WHERE task_id = ? ORDER BY rowid",
            (task_id,),
        ).fetchall()
        return [row[0] for row in rows]

    # =====================================================
    # Private writers
    # =====================================================

    def _save_steps(self, task: TaskState) -> None:
        self._conn.execute(
            "DELETE FROM task_steps WHERE task_id = ?",
            (task.task_id,),
        )
        for step in task.steps:
            self._insert_step(task.task_id, step)

    def _save_patches(self, task: TaskState) -> None:
        self._conn.execute(
            "DELETE FROM task_patches WHERE task_id = ?",
            (task.task_id,),
        )
        for patch in task.patches:
            self._insert_patch(task.task_id, patch)

    def _save_findings(self, task: TaskState) -> None:
        self._conn.execute(
            "DELETE FROM task_findings WHERE task_id = ?",
            (task.task_id,),
        )
        for finding in task.findings:
            self._insert_finding(task.task_id, finding)

    def _save_version_ids(self, task: TaskState) -> None:
        self._conn.execute(
            "DELETE FROM task_version_ids WHERE task_id = ?",
            (task.task_id,),
        )
        for entry in getattr(task, "_version_ids", []):
            self._conn.execute(
                "INSERT INTO task_version_ids (task_id, step_id, version_id, files)"
                " VALUES (?, ?, ?, ?)",
                (
                    task.task_id,
                    entry["step_id"],
                    entry["version_id"],
                    _json_list(entry["files"]),
                ),
            )

    def _save_completed_steps(self, task: TaskState) -> None:
        self._conn.execute(
            "DELETE FROM task_completed_steps WHERE task_id = ?",
            (task.task_id,),
        )
        for step_id in getattr(task, "completed_step_ids", []):
            self._conn.execute(
                "INSERT OR IGNORE INTO task_completed_steps (task_id, step_id)"
                " VALUES (?, ?)",
                (task.task_id, step_id),
            )
