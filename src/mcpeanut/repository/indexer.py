"""Repository indexer: SQLite + FTS5 index for source code search.

Uses SQLite's FTS5 virtual table for fast keyword search across source files.
The index stores file paths, content, language, and modification timestamps,
enabling persistent cross-session search over a codebase.

Usage::

    from mcpeanut.repository import RepositoryIndexer

    indexer = RepositoryIndexer("repo-index.db")
    scanned, indexed = indexer.create("/path/to/repo")
    results = indexer.search("error handling")
    indexer.close()
"""
from __future__ import annotations

import os
import pathlib
import sqlite3
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple



# Source code file extensions indexed by default.
SOURCE_EXTENSIONS: frozenset[str] = frozenset({
    '.py', '.js', '.ts', '.tsx', '.jsx', '.go', '.rs', '.java',
    '.c', '.h', '.cpp', '.hpp', '.cs', '.rb', '.php', '.sh',
    '.sql', '.html', '.css', '.json', '.md', '.yaml', '.yml',
    '.toml', '.xml',
})

# Directories commonly excluded from indexing.
DEFAULT_EXCLUDE_DIRS: frozenset[str] = frozenset({
    '.git', '__pycache__', '.venv', 'venv', 'node_modules',
    '.mypy_cache', '.pytest_cache', '.DS_Store', 'dist', 'build',
    '.idea', '.vscode', 'target', '.cache',
})


@dataclass
class SourceFile:
    """Represents a source code file in the repository."""
    path: str
    language: str
    size_bytes: int
    content: str
    last_modified: float


@dataclass
class SearchResult:
    """A single search result from the FTS5 index."""
    path: str
    language: str
    snippet: str


def detect_language(file_path: pathlib.Path) -> str:
    """Map file extension to language identifier."""
    language_map: dict[str, str] = {
        '.py': 'python', '.js': 'javascript', '.ts': 'typescript',
        '.tsx': 'typescriptreact', '.jsx': 'javascriptreact',
        '.go': 'go', '.rs': 'rust', '.java': 'java',
        '.c': 'c', '.h': 'c', '.cpp': 'c++', '.hpp': 'c++',
        '.cs': 'csharp', '.rb': 'ruby', '.php': 'php',
        '.sh': 'shell', '.sql': 'sql', '.html': 'html',
        '.css': 'css', '.json': 'json', '.md': 'markdown',
        '.yaml': 'yaml', '.yml': 'yaml', '.toml': 'toml',
        '.xml': 'xml',
    }
    return language_map.get(file_path.suffix.lower(), 'unknown')


class RepositoryIndexer:
    """SQLite + FTS5 index for source code files."""

    def __init__(self, db_path: str | pathlib.Path):
        self.db_path = pathlib.Path(db_path)
        self._conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS files_fts "
            "USING fts5(path, content, language, tokenize='unicode61')"
        )
        self._conn.commit()

    def create(
        self,
        root: str | pathlib.Path,
        exclude_dirs: Optional[Set[str]] = None,
    ) -> Tuple[int, int]:
        """Scan a directory tree and create the FTS5 index.

        Returns (files_scanned, files_indexed).
        """
        if exclude_dirs is None:
            exclude_dirs = DEFAULT_EXCLUDE_DIRS

        root_path = pathlib.Path(root)
        files_scanned = 0
        files_indexed = 0

        for root_dir, dirs, files in os.walk(root_path):
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            for filename in files:
                file_path = pathlib.Path(root_dir) / filename
                if file_path.suffix.lower() not in SOURCE_EXTENSIONS:
                    continue
                files_scanned += 1
                try:
                    rel_path = str(file_path.relative_to(root_path))
                    content = file_path.read_text(encoding="utf-8")
                    self._conn.execute(
                                            "INSERT OR REPLACE INTO files_fts (path, content, language) VALUES (?, ?, ?)",
                                            (rel_path, content, detect_language(file_path)),
                                        )
                    files_indexed += 1
                except (OSError, UnicodeDecodeError):
                    continue

        self._conn.commit()
        return files_scanned, files_indexed

    def update(
        self,
        root: str | pathlib.Path,
        exclude_dirs: Optional[Set[str]] = None,
    ) -> Tuple[int, int]:
        """Update the index by scanning all files again.

        Returns (files_scanned, files_updated).
        """
        return self.create(root, exclude_dirs)

    def search(self, query: str, limit: int = 10) -> List[SearchResult]:
        """Run an FTS5 keyword search and return results."""
        query = query.strip()
        if not query:
            return []

        cursor = self._conn.execute(
            "SELECT path, language FROM files_fts WHERE files_fts MATCH ? ORDER BY rowid DESC LIMIT ?",
            (query, limit),
        )

        results: List[SearchResult] = []
        for path, language in cursor:
            # Fetch content to build a snippet
            row = self._conn.execute(
                "SELECT content FROM files_fts WHERE path = ?", (path,)
            ).fetchone()
            if row is None:
                continue
            snippet = self._extract_snippet(row[0], query)
            results.append(SearchResult(path=path, language=language, snippet=snippet))

        return results

    def _extract_snippet(self, content: str, query: str) -> str:
        """Extract an inline snippet around the search term."""
        lines = content.splitlines()
        query_lower = query.lower()
        for i, line in enumerate(lines):
            if query_lower in line.lower():
                start = max(0, i - 2)
                end = min(len(lines), i + 2)
                snippet = "  ".join(lines[start:end])
                return snippet.replace("\n", "  ")
        return "not found"

    def close(self) -> None:
        """Close the SQLite connection."""
        self._conn.close()


def scan_source_files(
    root: str | pathlib.Path,
    exclude_dirs: Optional[Set[str]] = None,
) -> List[SourceFile]:
    """Scan a directory tree and return SourceFile objects for each source file."""
    if exclude_dirs is None:
        exclude_dirs = DEFAULT_EXCLUDE_DIRS

    root_path = pathlib.Path(root)
    files: List[SourceFile] = []

    for root_dir, dirs, filenames in os.walk(root_path):
        dirs[:] = [d for d in dirs if d not in exclude_dirs]
        for filename in filenames:
            file_path = pathlib.Path(root_dir) / filename
            if file_path.suffix.lower() not in SOURCE_EXTENSIONS:
                continue
            try:
                rel_path = str(file_path.relative_to(root_path))
                content = file_path.read_text(encoding="utf-8")
                stat = file_path.stat()
                files.append(SourceFile(
                    path=rel_path,
                    language=detect_language(file_path),
                    size_bytes=stat.st_size,
                    content=content,
                    last_modified=stat.st_mtime,
                ))
            except (OSError, UnicodeDecodeError):
                continue

    return files