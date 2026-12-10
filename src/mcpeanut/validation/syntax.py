"""Standalone Python syntax check for validation.

Deliberately independent of ``mcpeanut.coding.error_guards`` (which
returns rich GuardError objects for the coding engine): accuracy
checking only needs pass/fail plus a message, and importing coding
from validation would recreate the coding<->validation cycle.
"""

from __future__ import annotations

import ast
from pathlib import Path


def check_python_syntax(file_path: str) -> str | None:
    """Return an error message if *file_path* fails to parse, else None.

    A missing or unreadable file is not a syntax error and returns
    None, matching the coding engine's guard behaviour.
    """
    path = Path(file_path)
    if not path.exists():
        return None
    try:
        source = path.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return f"invalid syntax in {file_path}: {exc}"
    return None
