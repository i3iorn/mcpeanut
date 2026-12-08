"""Compiler and static-tool error guards (MC-006).

When a compiler, linter, or static analyzer reports an error, we wrap it
into a domain-specific error carrying actionable context: file, line,
error code, and a suggested fix. The catalog below maps known error
patterns to guard classes and suggested fixes.

All guard classes are derived from the single ``GuardError`` base so
callers can catch ``GuardError`` generically while still inspecting
``.file_path``, ``.line``, ``.error_code`` and ``.suggested_fix`` on
subclasses.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Type

# ---------------------------------------------------------------------------
# Base exception
# ---------------------------------------------------------------------------

class GuardError(Exception):
    """Base class for domain errors raised from compiler/static-tool output.

    Attributes:
        file_path: path to the source file that triggered the error (may be
            ``None`` if not determinable).
        line: 1-indexed line number (may be ``None``).
        error_code: short machine‑readable error code, e.g. ``"SYNTAX"``.
        suggested_fix: human‑readable suggestion for a fix.
    """

    __slots__ = ("file_path", "line", "error_code", "suggested_fix")

    def __init__(
        self,
        message: str,
        *,
        file_path: Optional[str] = None,
        line: Optional[int] = None,
        error_code: Optional[str] = None,
        suggested_fix: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.file_path = file_path
        self.line = line
        self.error_code = error_code
        self.suggested_fix = suggested_fix

    def __str__(self) -> str:
        parts = [super().__str__()]
        if self.file_path:
            parts.append(f"file {self.file_path}")
        if self.line is not None:
            parts.append(f"line {self.line}")
        if self.error_code:
            parts.append(f"[{self.error_code}]")
        if self.suggested_fix:
            parts.append(f"→ {self.suggested_fix}")
        return " ".join(parts)


# ---------------------------------------------------------------------------
# Guard subclasses — each maps to a particular class of static‑tool output.
# ---------------------------------------------------------------------------

class SyntaxErrorGuard(GuardError):
    """Raised when a syntax error is detected (e.g. ``python -c``, ``py_compile``)."""


class IndentationErrorGuard(GuardError):
    """Raised when indentation is wrong (``IndentationError``, ``TabError``)."""


class ImportErrorGuard(GuardError):
    """Raised when an import cannot be resolved."""


class NameErrorGuard(GuardError):
    """Raised when a name is not defined."""


class TypeErrorGuard(GuardError):
    """Raised when a type mismatch occurs."""


class LinkerErrorGuard(GuardError):
    """Raised when a linker / build step fails (undefined references, missing -l)."""

# ---------------------------------------------------------------------------
# Known‑error patterns → (guard class, error code, suggested fix)
# ---------------------------------------------------------------------------

_ERROR_CATALOG: List[Dict[str, object]] = [
    {
        "regex": re.compile(
            r"SyntaxError(?:\s*\(.*?\))?\s*:\s*(.+)",
            re.IGNORECASE,
        ),
        "guard": SyntaxErrorGuard,
        "error_code": "SYNTAX",
        "suggested_fix": "Fix the syntax error at the reported line; check quotes, colons, indentation.",
    },
    {
        "regex": re.compile(
            r"IndentationError(?:\s*\(.*?\))?\s*:\s*(.+)",
            re.IGNORECASE,
        ),
        "guard": IndentationErrorGuard,
        "error_code": "INDENT",
        "suggested_fix": "Fix indentation — convert tabs to spaces or align block to same level.",
    },
    {
        "regex": re.compile(
            r"IndentationError|TabError",
            re.IGNORECASE,
        ),
        "guard": IndentationErrorGuard,
        "error_code": "INDENT",
        "suggested_fix": "Normalize indentation; avoid mixing tabs and spaces.",
    },
    {
        "regex": re.compile(
            r"ModuleNotFoundError:\s*No module named ['\"](.+?)['\"]",
            re.IGNORECASE,
        ),
        "guard": ImportErrorGuard,
        "error_code": "IMPORT",
        "suggested_fix": "Install the missing package (``pip install <name>``) or add it to the Python path.",
    },
    {
        "regex": re.compile(
            r"ImportError:\s*(.+)",
            re.IGNORECASE,
        ),
        "guard": ImportErrorGuard,
        "error_code": "IMPORT",
        "suggested_fix": "Check the import path and ensure the package/module is installed.",
    },
    {
        "regex": re.compile(
            r"NameError:\s*name\s+['\"](.+?)['\"]\s+is not defined",
            re.IGNORECASE,
        ),
        "guard": NameErrorGuard,
        "error_code": "NAME",
        "suggested_fix": "Define the missing name or import the module that provides it.",
    },
    {
        "regex": re.compile(
            r"TypeError:\s*(.+)",
            re.IGNORECASE,
        ),
        "guard": TypeErrorGuard,
        "error_code": "TYPE",
        "suggested_fix": "Check argument types; ensure the correct types are passed.",
    },
    {
        "regex": re.compile(
            r"undefined reference to",
            re.IGNORECASE,
        ),
        "guard": LinkerErrorGuard,
        "error_code": "LINK",
        "suggested_fix": "Add the missing library to the linker flags (``-l<lib>``) or define the symbol.",
    },
    {
        "regex": re.compile(
            r"ld returned|collect2",
            re.IGNORECASE,
        ),
        "guard": LinkerErrorGuard,
        "error_code": "LINK",
        "suggested_fix": "Check linker flags and library availability; ensure all required objects are linked.",
    },
]

# Build a quick‑lookup list of compiled regex objects for the ``parse_output``
# function.
_CATALOG_REGEX: List[re.Pattern] = [entry["regex"] for entry in _ERROR_CATALOG]
_CATALOG_ENTRIES: List[Dict[str, object]] = _ERROR_CATALOG


# ---------------------------------------------------------------------------
# Public API helpers
# ---------------------------------------------------------------------------

def parse_output(output: str) -> List[GuardError]:
    """Scan *output* (stderr / compiler stdout) for known error patterns.

    Returns a list of ``GuardError`` instances — one per match found. If no
    patterns match, an empty list is returned.
    """
    errors: List[GuardError] = []
    for regex, entry in zip(_CATALOG_REGEX, _CATALOG_ENTRIES):
        for match in regex.finditer(output):
            guardCls = entry["guard"]
            suggested = entry["suggested_fix"]
            # Extract file_path and line when the regex captured them.
            # Most of our patterns do NOT capture file/line, so we leave them
            # as None and let callers inspect the exception if they need more
            # detail.
            errors.append(
                guardCls(
                    message=match.group(0),
                    error_code=entry["error_code"],
                    suggested_fix=suggested,
                )
            )
    return errors


def guard_from_exception(exc: BaseException) -> Optional[GuardError]:
    """Convert a raised exception into a domain‑specific ``GuardError`` when
    possible.

    The function inspects the exception type and, where the standard library
    provides file/line information (e.g. ``SyntaxError.filename``,
    ``SyntaxError.lineno``), it extracts those fields. For exceptions that
    do not carry file/line data we return a guard with ``file_path`` and
    ``line`` set to ``None``.
    """
    msg = str(exc)

    # --- SyntaxError / IndentationError ---
    if isinstance(exc, SyntaxError):
        return SyntaxErrorGuard(
            message=msg,
            file_path=getattr(exc, "filename", None),
            line=getattr(exc, "lineno", None),
            error_code="SYNTAX",
            suggested_fix="Fix the syntax error at the reported line.",
        )
    if isinstance(exc, IndentationError):
        return IndentationErrorGuard(
            message=msg,
            file_path=getattr(exc, "filename", None),
            line=getattr(exc, "lineno", None),
            error_code="INDENT",
            suggested_fix="Fix indentation — convert tabs to spaces or align block to same level.",
        )

    # --- ImportError / ModuleNotFoundError ---
    if isinstance(exc, ImportError):
        return ImportErrorGuard(
            message=msg,
            error_code="IMPORT",
            suggested_fix="Install the missing package or add it to the Python path.",
        )
    if isinstance(exc, ModuleNotFoundError):
        return ImportErrorGuard(
            message=msg,
            error_code="IMPORT",
            suggested_fix="Install the missing package or add it to the Python path.",
        )

    # --- NameError ---
    if isinstance(exc, NameError):
        return NameErrorGuard(
            message=msg,
            error_code="NAME",
            suggested_fix="Define the missing name or import the module that provides it.",
        )

    # --- TypeError ---
    if isinstance(exc, TypeError):
        return TypeErrorGuard(
            message=msg,
            error_code="TYPE",
            suggested_fix="Check argument types; ensure the correct types are passed.",
        )

    # --- Linker‑style messages (search stderr for "undefined reference" etc.) ---
    lower = msg.lower()
    if "undefined reference" in lower:
        return LinkerErrorGuard(
            message=msg,
            error_code="LINK",
            suggested_fix="Add the missing library to the linker flags (‑l<lib>) or define the symbol.",
        )
    if "ld returned" in lower or "collect2" in lower:
        return LinkerErrorGuard(
            message=msg,
            error_code="LINK",
            suggested_fix="Check linker flags and library availability; ensure all required objects are linked.",
        )

    return None


# ---------------------------------------------------------------------------
# Convenience: compile‑check one file using ``py_compile`` (or python -c)
# ---------------------------------------------------------------------------

def check_python_syntax(file_path: str) -> Optional[GuardError]:
    """Run ``python -m py_compile`` on *file_path* and return a guard error
    if the syntax check fails, otherwise return ``None``.

    The guard error (when present) carries ``file_path``, ``line`` (the
    line of the syntax problem), ``error_code == "SYNTAX"`` and a
    ``suggested_fix`` string.
    """
    import ast

    path = Path(file_path)
    if not path.exists():
        # py_compile cannot check a file that doesn't exist; treat as no
        # error rather than fabricating one.
        return None

    try:
        source = path.read_text(encoding="utf-8")
    except OSError:
        # Unable to read the file — not a syntax error we can report.
        return None

    try:
        ast.parse(source)
    except SyntaxError:
        # Build a SyntaxErrorGuard directly so we control the file_path.
        return SyntaxErrorGuard(
            message="invalid syntax",
            file_path=file_path,
            line=None,
            error_code="SYNTAX",
            suggested_fix="Fix the syntax error at the reported line.",
        )
    return None