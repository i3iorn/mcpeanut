"""Tests for MC-006 compiler/static-tool error guards."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

from mcpeanut.coding.error_guards import (
    GuardError,
    SyntaxErrorGuard,
    IndentationErrorGuard,
    ImportErrorGuard,
    NameErrorGuard,
    TypeErrorGuard,
    LinkerErrorGuard,
    parse_output,
    guard_from_exception,
    check_python_syntax,
)


# ---------------------------------------------------------------------------
# GuardError subclasses and attributes
# ---------------------------------------------------------------------------


def test_guard_error_carries_context():
    guard = GuardError(
        "boom",
        file_path="src/app.py",
        line=42,
        error_code="ERR",
        suggested_fix="rewrite the line",
    )
    assert guard.file_path == "src/app.py"
    assert guard.line == 42
    assert guard.error_code == "ERR"
    assert guard.suggested_fix == "rewrite the line"


def test_guard_error_str_includes_context():
    guard = GuardError("fail", file_path="a.py", line=3, error_code="E1")
    text = str(guard)
    assert "fail" in text
    assert "file a.py" in text
    assert "line 3" in text
    assert "[E1]" in text


def test_guard_error_is_base_exception():
    assert issubclass(GuardError, Exception)
    assert issubclass(SyntaxErrorGuard, GuardError)
    assert issubclass(LinkerErrorGuard, GuardError)


# ---------------------------------------------------------------------------
# guard_from_exception
# ---------------------------------------------------------------------------


def test_guard_from_exception_syntax_error():
    try:
        raise SyntaxError("invalid syntax", "script.py", 10)
    except SyntaxError as exc:
        guard = guard_from_exception(exc)
    assert isinstance(guard, SyntaxErrorGuard)
    assert guard.error_code == "SYNTAX"
    assert guard.suggested_fix is not None


def test_guard_from_exception_import_error():
    try:
        raise ImportError("No module named 'foo'")
    except ImportError as exc:
        guard = guard_from_exception(exc)
    assert isinstance(guard, ImportErrorGuard)
    assert guard.error_code == "IMPORT"


def test_guard_from_exception_module_not_found():
    guard = guard_from_exception(ModuleNotFoundError("No module named 'bar'"))
    assert isinstance(guard, ImportErrorGuard)


def test_guard_from_exception_name_error():
    guard = guard_from_exception(NameError("name 'x' is not defined"))
    assert isinstance(guard, NameErrorGuard)
    assert guard.error_code == "NAME"


def test_guard_from_exception_type_error():
    guard = guard_from_exception(TypeError("unsupported operand"))
    assert isinstance(guard, TypeErrorGuard)
    assert guard.error_code == "TYPE"


def test_guard_from_exception_undefined_reference():
    guard = guard_from_exception(
        Exception("undefined reference to `main'")
    )
    assert isinstance(guard, LinkerErrorGuard)
    assert guard.error_code == "LINK"


def test_guard_from_exception_ld_returned():
    guard = guard_from_exception(
        Exception("ld returned 1 exit status")
    )
    assert isinstance(guard, LinkerErrorGuard)


def test_guard_from_exception_unknown():
    assert guard_from_exception(ValueError("just wrong")) is None


# ---------------------------------------------------------------------------
# parse_output
# ---------------------------------------------------------------------------


def test_parse_output_syntax_error():
    out = "  File \"main.py\", line 3\nSyntaxError: invalid syntax"
    errors = parse_output(out)
    assert errors
    assert isinstance(errors[0], SyntaxErrorGuard)
    assert errors[0].error_code == "SYNTAX"


def test_parse_output_indentation_error():
    out = "IndentationError: unexpected indent"
    errors = parse_output(out)
    assert errors
    assert isinstance(errors[0], IndentationErrorGuard)


def test_parse_output_import_error():
    out = "ModuleNotFoundError: No module named 'requests'"
    errors = parse_output(out)
    assert errors
    assert isinstance(errors[0], ImportErrorGuard)


def test_parse_output_name_error():
    out = "NameError: name 'foo' is not defined"
    errors = parse_output(out)
    assert errors
    assert isinstance(errors[0], NameErrorGuard)


def test_parse_output_type_error():
    out = "TypeError: 'int' object is not callable"
    errors = parse_output(out)
    assert errors
    assert isinstance(errors[0], TypeErrorGuard)


def test_parse_output_linker_error():
    out = "undefined reference to `foo'"
    errors = parse_output(out)
    assert errors
    assert isinstance(errors[0], LinkerErrorGuard)


def test_parse_output_no_match():
    assert parse_output("everything looks fine") == []


# ---------------------------------------------------------------------------
# check_python_syntax
# ---------------------------------------------------------------------------


def test_check_python_syntax_valid_file():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "good.py"
        path.write_text("x = 1\n", encoding="utf-8")
        assert check_python_syntax(str(path)) is None


def test_check_python_syntax_invalid_file():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.py"
        path.write_text("x =\n", encoding="utf-8")
        guard = check_python_syntax(str(path))
        assert guard is not None
        assert isinstance(guard, SyntaxErrorGuard)
        assert guard.error_code == "SYNTAX"
        assert guard.file_path == str(path)


def test_check_python_syntax_missing_file():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "nope.py"
        assert check_python_syntax(str(path)) is None
