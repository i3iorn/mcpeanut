"""Non-destructive version store backed by an internal git repo.

Every change to project files is snapshotted before it happens.
Versions can be listed and restored. Nothing is ever overwritten.
The internal repo lives at ``<root>/.mcpeanut_versions/`` so it never
interferes with the user's own ``.git`` workflow.
"""

from __future__ import annotations

import os
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


class VersionStore:
    """Local, non-destructive version store.

    Uses an internal git repo to snapshot file contents before changes.
    Each snapshot is a commit; restoring checks files out of that commit.
    """

    def __init__(self, root: str | Path = ".mcpeanut_versions") -> None:
        self.root = Path(root).resolve()
        # Serialize git operations: concurrent snapshot/restore from
        # daemon worker and watcher threads would otherwise race on
        # the internal repo's index lock.
        self._lock = threading.RLock()
        self._ensure_repo()

    def _git_env(self) -> dict[str, str]:
        """Environment for git subprocesses with interactive prompting disabled.

        `GIT_TERMINAL_PROMPT=0` prevents git from prompting for
        credentials on stdin, which would hang a background daemon.
        """
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        return env

    # ------------------------------------------------------------------
    # Internal repo management
    # ------------------------------------------------------------------

    def _ensure_repo(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if not (self.root / ".git").exists():
            subprocess.run(
                ["git", "init", "--quiet"],
                env=self._git_env(),
                cwd=self.root,
                check=True,
                capture_output=True,
            )
        self._set_config("user.email", "mcpeanut@local")
        self._set_config("user.name", "McPeanut Versioning")

    def _set_config(self, key: str, value: str) -> None:
        subprocess.run(
            ["git", "config", key, value],
            env=self._git_env(),
            cwd=self.root,
            check=True,
            capture_output=True,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    # Public wrappers serialize every git operation (see __init__).

    def save_snapshot(self, file_paths, message, *, project_root="."):
        with self._lock:
            return self._save_snapshot(
                file_paths, message, project_root=project_root
            )

    def restore_snapshot(self, version_id, file_paths=None, *, project_root="."):
        with self._lock:
            return self._restore_snapshot(
                version_id, file_paths, project_root=project_root
            )

    def list_snapshots(self):
        with self._lock:
            return self._list_snapshots()

    def has_versions(self):
        with self._lock:
            return self._has_versions()

    def _save_snapshot(
        self,
        file_paths: list[str],
        message: str,
        *,
        project_root: str | Path = ".",
    ) -> str:
        """Snapshot the current content of ``file_paths`` as a new version.

        Files are copied from the project root into the internal repo's
        working tree, staged, and committed.  Nothing in the project is
        modified by this call.

        Returns the version id (full git commit hash).
        """
        project = Path(project_root).resolve()
        for rel_path in file_paths:
            rel = Path(rel_path)
            if rel.is_absolute():
                raise ValueError(f"Snapshot path must be relative: {rel_path!r}")
            src = (project / rel).resolve()
            dst = (self.root / rel).resolve()
            if not src.is_relative_to(project) or not dst.is_relative_to(self.root):
                raise ValueError(f"Snapshot path escapes root: {rel_path!r}")
            if src.exists() and src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.read_bytes())
            elif dst.exists():
                # File existed in a previous snapshot but is now gone:
                # record the deletion so a restore brings back absence.
                dst.unlink(missing_ok=True)

        subprocess.run(
            ["git", "add", "-A"],
            env=self._git_env(),
            cwd=self.root,
            check=True,
            capture_output=True,
        )

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            env=self._git_env(),
            cwd=self.root,
            check=True,
            capture_output=True,
            text=True,
        )
        if not status.stdout.strip() and self._has_versions():
            hash_result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                env=self._git_env(),
                cwd=self.root,
                check=True,
                capture_output=True,
                text=True,
            )
            return hash_result.stdout.strip()

        timestamp = datetime.now(timezone.utc).isoformat()
        full_message = f"{message}\n\n{timestamp}"

        commit = subprocess.run(
            ["git", "commit", "--message", full_message],
            env=self._git_env(),
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        if commit.returncode != 0:
            raise RuntimeError(
                f"git commit failed (rc={commit.returncode}): "
                f"{commit.stderr.strip() or commit.stdout.strip()}"
            )

        hash_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            env=self._git_env(),
            cwd=self.root,
            check=True,
            capture_output=True,
            text=True,
        )
        return hash_result.stdout.strip()

    def _restore_snapshot(
        self,
        version_id: str,
        file_paths: Optional[list[str]] = None,
        *,
        project_root: str | Path = ".",
    ) -> None:
        """Restore files from a version back into the project root.

        If ``file_paths`` is None, every file tracked in that version is
        restored.  Existing files are overwritten with the versioned
        content — this is the deliberate, user-requested rollback path.
        """
        project = Path(project_root).resolve()

        if file_paths:
            subprocess.run(
                ["git", "checkout", version_id, "--"] + file_paths,
                env=self._git_env(),
                cwd=self.root,
                check=True,
                capture_output=True,
            )
            for rel_path in file_paths:
                src = self.root / rel_path
                dst = project / rel_path
                if src.exists() and src.is_file():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(src.read_bytes())
                else:
                    dst.unlink(missing_ok=True)
        else:
            subprocess.run(
                ["git", "checkout", version_id, "--", "."],
                env=self._git_env(),
                cwd=self.root,
                check=True,
                capture_output=True,
            )
            # Copy every tracked file back to the project root.
            tracked = subprocess.run(
                ["git", "ls-tree", "-r", "--name-only", version_id],
                env=self._git_env(),
                cwd=self.root,
                check=True,
                capture_output=True,
                text=True,
            )
            for rel_path in tracked.stdout.strip().splitlines():
                if not rel_path:
                    continue
                src = self.root / rel_path
                dst = project / rel_path
                if src.exists() and src.is_file():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(src.read_bytes())
                else:
                    dst.unlink(missing_ok=True)

    def _list_snapshots(self) -> list[dict]:
        """List all versions, newest first."""
        result = subprocess.run(
            [
                "git",
                "log",
                "--pretty=format:%H%x09%s%x09%ad",
                "--date=iso",
            ],
            env=self._git_env(),
            cwd=self.root,
            check=True,
            capture_output=True,
            text=True,
        )
        snapshots: list[dict] = []
        for line in result.stdout.strip().splitlines():
            if not line:
                continue
            parts = line.split("\t", 2)
            if len(parts) == 3:
                snapshots.append(
                    {
                        "id": parts[0],
                        "short_id": parts[0][:12],
                        "message": parts[1],
                        "timestamp": parts[2],
                    }
                )
        return snapshots

    def _has_versions(self) -> bool:
        """True if at least one snapshot exists."""
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            env=self._git_env(),
            cwd=self.root,
            capture_output=True,
        )
        return result.returncode == 0
