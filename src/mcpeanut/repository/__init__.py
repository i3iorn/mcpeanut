"""Repository indexer for source code search and retrieval.

Provides a SQLite-backed FTS5 index for fast keyword search across
source code files in a repository.

Usage::

    from mcpeanut.repository import RepositoryIndexer

    indexer = RepositoryIndexer("repo-index.db")
    indexer.create("/path/to/repo")
    results = indexer.search("error handling")
    indexer.close()
"""
from __future__ import annotations

from .indexer import RepositoryIndexer, SourceFile, scan_source_files, detect_language

__all__ = [
    "RepositoryIndexer",
    "SourceFile",
    "scan_source_files",
    "detect_language",
]