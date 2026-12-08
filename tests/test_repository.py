"""Tests for the repository indexer (SQLite + FTS5).

These tests validate the core indexing and search functionality
that enables persistent code-search across sessions.
"""

import os
import tempfile
from pathlib import Path

import pytest

from mcpeanut.repository import RepositoryIndexer, SourceFile, scan_source_files, detect_language


def _cleanup_db(db_path: Path) -> None:
    """Remove SQLite sidecar files and the main database so Windows temp-dir cleanup can proceed."""
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(db_path) + suffix)
        if sidecar.exists():
            try:
                sidecar.unlink()
            except OSError:
                pass
    # Also remove the main database file if it was left behind.
    db_file = Path(str(db_path))
    if db_file.exists():
        try:
            db_file.unlink()
        except OSError:
            pass


def test_detect_language():
    """Language detection via file extension."""
    assert detect_language(Path("foo.py")) == "python"
    assert detect_language(Path("bar.js")) == "javascript"
    assert detect_language(Path("baz.ts")) == "typescript"
    assert detect_language(Path("qux.sql")) == "sql"
    assert detect_language(Path("unknown.xyz")) == "unknown"


def test_repository_indexer_create_and_search():
    """Create an index from a temporary repo and search it."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo = Path(tmpdir)
        (repo / "main.py").write_text("def hello():\n    print(\"hello world\")\n")
        (repo / "utils.py").write_text("def helper():\n    return 42\n")
        (repo / "README.md").write_text("# Test Repo\n\nThis is a test.\n")

        db = Path(tmpdir) / "index.db"
        indexer = RepositoryIndexer(db)
        scanned, indexed = indexer.create(repo)
        assert scanned == 3
        assert indexed == 3

        # Search for "hello"
        results = indexer.search("hello")
        assert len(results) >= 1
        paths = {r.path for r in results}
        assert any("main.py" in p for p in paths)

        # Search for "helper"
        results = indexer.search("helper")
        assert len(results) >= 1
        paths = {r.path for r in results}
        assert any("utils.py" in p for p in paths)

        indexer.close()
        _cleanup_db(db)


def test_repository_indexer_scan_source_files():
    """scan_source_files returns SourceFile objects."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo = Path(tmpdir)
        (repo / "app.py").write_text("print('hello')\n")
        (repo / "data.json").write_text('{"key": "value"}')

        files = scan_source_files(repo)
        assert any(f.path == "app.py" for f in files)
        assert any(f.path == "data.json" for f in files)

        # Check SourceFile attributes
        for f in files:
            assert isinstance(f.path, str)
            assert isinstance(f.language, str)
            assert isinstance(f.size_bytes, int)
            assert isinstance(f.content, str)
            assert isinstance(f.last_modified, float)


def test_repository_indexer_search_empty_query():
    """Empty query returns no results."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo = Path(tmpdir)
        (repo / "main.py").write_text("def hello():\n    pass\n")

        db = Path(tmpdir) / "index.db"
        indexer = RepositoryIndexer(db)
        indexer.create(repo)

        results = indexer.search("")
        assert results == []

        results = indexer.search("   ")
        assert results == []

        indexer.close()
        _cleanup_db(db)


def test_repository_indexer_search_no_match():
    """Query that matches nothing returns no results."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo = Path(tmpdir)
        (repo / "main.py").write_text("def hello():\n    pass\n")

        db = Path(tmpdir) / "index.db"
        indexer = RepositoryIndexer(db)
        indexer.create(repo)

        results = indexer.search("nonexistent_xyz_123")
        assert results == []

        indexer.close()
        _cleanup_db(db)


def test_repository_indexer_search_md_file():
    """Search inside markdown files works."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo = Path(tmpdir)
        (repo / "README.md").write_text("# hello world\n\nThis is a **hello** test.\n")

        db = Path(tmpdir) / "index.db"
        indexer = RepositoryIndexer(db)
        indexer.create(repo)

        results = indexer.search("hello")
        assert len(results) >= 1
        # At least one result should have path containing README
        assert any("README" in r.path for r in results)

        indexer.close()
        _cleanup_db(db)


def test_repository_indexer_search_goes_across_dirs():
    """Search can find files in subdirectories."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo = Path(tmpdir)
        (repo / "sub" / "main.py").parent.mkdir(parents=True, exist_ok=True)
        (repo / "sub" / "main.py").write_text("def greet():\n    return 'hello'\n")

        db = Path(tmpdir) / "index.db"
        indexer = RepositoryIndexer(db)
        scanned, indexed = indexer.create(repo)
        assert indexed >= 1

        results = indexer.search("greet")
        assert len(results) >= 1
        assert any("sub" in r.path for r in results)

        indexer.close()
        _cleanup_db(db)