"""Built-in in-process workspace tools.

These tools let MCPeanut inspect and edit the current working
directory without launching an external MCP server or needing a
servers-file. They are registered on the MCPServerManager via
:meth:`peanut_mcp.MCPServerManager.register_local_tools` and flow
through the same tool registry / executor / policy plumbing as
external tools.

Mutating tool (``workspace.write_file``) has no MCP readOnlyHint, so
``tools.require_approval_for_mutations`` treats it as a mutation and
denies it by default when no approval callback is available.
"""

from __future__ import annotations

import fnmatch
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Callable

from peanut_logging import get_logger
from peanut_mcp import MCPServerManager, MCPToolResult

from .config import (
    BUILTIN_IGNORED_DIRS,
    BUILTIN_LIST_MAX_ENTRIES,
    BUILTIN_READ_MAX_CHARS,
    BUILTIN_READ_MAX_LINES,
    BUILTIN_SEARCH_MAX_FILE_BYTES,
    BUILTIN_SEARCH_MAX_RESULTS,
)

_logger = get_logger(__name__)

_Handler = Callable[[dict[str, Any]], MCPToolResult]

_LINE_TEXT_CLIP = 300
_READ_START_LINE_MAX = 10_000_000


def _ok(payload: dict[str, Any]) -> MCPToolResult:
    return MCPToolResult(
        content=[
            {
                "type": "text",
                "text": json.dumps(payload, indent=2, default=str),
            }
        ]
    )


def _guarded(
    payload_builder: Callable[..., dict[str, Any]],
    arguments: dict[str, Any],
    root: Path | None = None,
) -> MCPToolResult:
    try:
        return _ok(payload_builder(arguments, root))
    except (ValueError, OSError) as exc:
        return MCPToolResult.error(str(exc))


def _resolve_path(
    arguments: dict[str, Any],
    key: str = "path",
    default: str | None = None,
    *,
    root: Path | None = None,
) -> Path:
    value = arguments.get(key, default)
    if value is None:
        value = default
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{key}' must be a non-empty string.")
    try:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = (root if root is not None else Path.cwd()) / path
        return path.resolve()
    except (TypeError, ValueError, OSError) as exc:
        raise ValueError(f"Invalid path {value!r}: {exc}") from exc


def _clamp_int(
    arguments: dict[str, Any],
    key: str,
    default: int,
    *,
    minimum: int,
    maximum: int,
) -> int:
    value = arguments.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"'{key}' must be an integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{key}' must be an integer.") from exc
    if parsed < minimum or parsed > maximum:
        raise ValueError(
            f"'{key}' must be between {minimum} and {maximum}."
        )
    return parsed


def _bool_arg(
    arguments: dict[str, Any],
    key: str,
    default: bool,
) -> bool:
    value = arguments.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
    raise ValueError(f"'{key}' must be a boolean.")


def _string_arg(
    arguments: dict[str, Any],
    key: str,
    default: str | None = None,
) -> str:
    value = arguments.get(key, default)
    if value is None or not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{key}' must be a non-empty string.")
    return value


def _glob_matches(relative_path: Path, name: str, pattern: str) -> bool:
    target = relative_path.as_posix() if "/" in pattern else name
    return fnmatch.fnmatch(target, pattern)


def _iter_candidate_files(
    base: Path,
    glob_pattern: str,
) -> Iterator[tuple[Path, Path]]:
    """Yield ``(path, relative_path)`` pairs for search, bounded dirs."""

    if base.is_file():
        if _glob_matches(Path(base.name), base.name, glob_pattern):
            yield base, Path(base.name)
        return

    for dirpath, dirnames, filenames in os.walk(
        base, followlinks=False
    ):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in BUILTIN_IGNORED_DIRS
        )
        current = Path(dirpath)
        rel_dir = current.relative_to(base)
        for name in sorted(filenames):
            relative = (
                rel_dir / name
                if rel_dir != Path(".")
                else Path(name)
            )
            if _glob_matches(relative, name, glob_pattern):
                yield current / name, relative


# ------------------------------------------------------------
# workspace.list_files
# ------------------------------------------------------------


def _list_files_payload(
    arguments: dict[str, Any], root: Path | None = None
) -> dict[str, Any]:
    base = _resolve_path(arguments, "path", ".", root=root)
    if not base.exists():
        raise ValueError(f"Path does not exist: {base}")
    if not base.is_dir():
        raise ValueError(f"Path is not a directory: {base}")

    pattern = _string_arg(arguments, "pattern", "*")
    recursive = _bool_arg(arguments, "recursive", True)
    limit = _clamp_int(
        arguments,
        "limit",
        BUILTIN_LIST_MAX_ENTRIES,
        minimum=1,
        maximum=BUILTIN_LIST_MAX_ENTRIES,
    )

    entries: list[dict[str, Any]] = []
    truncated = False

    def add_entry(path: Path, relative: Path) -> bool:
        nonlocal truncated
        if not _glob_matches(relative, path.name, pattern):
            return True
        if len(entries) >= limit:
            truncated = True
            return False
        if path.is_dir():
            kind = "directory"
            size = None
        elif path.is_file():
            kind = "file"
            try:
                size = path.stat().st_size
            except OSError:
                size = None
        else:
            kind = "other"
            size = None
        entries.append(
            {
                "path": relative.as_posix(),
                "type": kind,
                "size": size,
            }
        )
        return True

    stopped = False
    if recursive:
        for dirpath, dirnames, filenames in os.walk(
            base, followlinks=False
        ):
            dirnames[:] = sorted(
                name
                for name in dirnames
                if name not in BUILTIN_IGNORED_DIRS
            )
            current = Path(dirpath)
            rel_dir = current.relative_to(base)
            for name in sorted(filenames + dirnames):
                relative = (
                    rel_dir / name
                    if rel_dir != Path(".")
                    else Path(name)
                )
                if not add_entry(current / name, relative):
                    stopped = True
                    break
            if stopped:
                break
    else:
        for child in sorted(base.iterdir(), key=lambda item: item.name):
            if child.is_dir() and child.name in BUILTIN_IGNORED_DIRS:
                continue
            if not add_entry(child, Path(child.name)):
                break

    return {
        "root": str(base),
        "pattern": pattern,
        "recursive": recursive,
        "entries": entries,
        "count": len(entries),
        "truncated": truncated,
    }


# ------------------------------------------------------------
# workspace.read_file
# ------------------------------------------------------------


def _read_file_payload(
    arguments: dict[str, Any], root: Path | None = None
) -> dict[str, Any]:
    path = _resolve_path(arguments, root=root)
    if not path.exists():
        raise ValueError(f"File does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    start_line = _clamp_int(
        arguments,
        "start_line",
        1,
        minimum=1,
        maximum=_READ_START_LINE_MAX,
    )
    max_lines = _clamp_int(
        arguments,
        "max_lines",
        BUILTIN_READ_MAX_LINES,
        minimum=1,
        maximum=BUILTIN_READ_MAX_LINES,
    )
    max_chars = _clamp_int(
        arguments,
        "max_chars",
        BUILTIN_READ_MAX_CHARS,
        minimum=1,
        maximum=BUILTIN_READ_MAX_CHARS,
    )

    selected: list[str] = []
    characters_used = 0
    total_lines = 0
    end_line = start_line - 1
    truncated = False

    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            total_lines = number
            if number < start_line:
                continue
            if "\x00" in line:
                raise ValueError(
                    f"File appears to be binary and cannot be read as text: {path}"
                )
            if len(selected) >= max_lines:
                truncated = True
                continue
            remaining = max_chars - characters_used
            if remaining <= 0:
                truncated = True
                continue
            if len(line) > remaining:
                fragment = line[:remaining]
                selected.append(fragment)
                characters_used += len(fragment)
                end_line = number
                truncated = True
            else:
                selected.append(line)
                characters_used += len(line)
                end_line = number

    return {
        "path": str(path),
        "start_line": start_line,
        "end_line": end_line,
        "total_lines": total_lines,
        "content": "".join(selected),
        "truncated": truncated,
    }


# ------------------------------------------------------------
# workspace.search_files
# ------------------------------------------------------------


def _search_files_payload(
    arguments: dict[str, Any], root: Path | None = None
) -> dict[str, Any]:
    needle = _string_arg(arguments, "pattern")
    base = _resolve_path(arguments, "path", ".", root=root)
    if not base.exists():
        raise ValueError(f"Path does not exist: {base}")
    if not (base.is_file() or base.is_dir()):
        raise ValueError(f"Path is neither a file nor directory: {base}")

    glob_pattern = _string_arg(arguments, "glob", "*")
    max_results = _clamp_int(
        arguments,
        "max_results",
        BUILTIN_SEARCH_MAX_RESULTS,
        minimum=1,
        maximum=BUILTIN_SEARCH_MAX_RESULTS,
    )

    results: list[dict[str, Any]] = []
    truncated = False
    needle_lower = needle.lower()

    for file_path, relative in _iter_candidate_files(base, glob_pattern):
        try:
            if file_path.stat().st_size > BUILTIN_SEARCH_MAX_FILE_BYTES:
                continue
            data = file_path.read_bytes()
        except OSError:
            continue
        if b"\x00" in data[:4096]:
            continue
        text = data.decode("utf-8", errors="ignore")
        for line_number, line in enumerate(text.splitlines(), start=1):
            if needle_lower not in line.lower():
                continue
            if len(results) >= max_results:
                truncated = True
                break
            results.append(
                {
                    "path": relative.as_posix(),
                    "line": line_number,
                    "text": line.strip()[:_LINE_TEXT_CLIP],
                }
            )
        if truncated:
            break

    return {
        "root": str(base),
        "pattern": needle,
        "glob": glob_pattern,
        "results": results,
        "count": len(results),
        "truncated": truncated,
    }


# ------------------------------------------------------------
# workspace.write_file
# ------------------------------------------------------------


def _write_file_payload(
    arguments: dict[str, Any], root: Path | None = None
) -> dict[str, Any]:
    path = _resolve_path(arguments, root=root)
    if "content" not in arguments:
        raise ValueError("'content' is required.")
    content = arguments.get("content")
    if not isinstance(content, str):
        raise ValueError("'content' must be a string.")
    create_parents = _bool_arg(arguments, "create_parents", True)

    if path.exists() and path.is_dir():
        raise ValueError(f"Path is a directory: {path}")
    parent = path.parent
    if not parent.exists():
        if not create_parents:
            raise ValueError(
                f"Parent directory does not exist: {parent}"
            )
        parent.mkdir(parents=True, exist_ok=True)
    elif not parent.is_dir():
        raise ValueError(f"Parent path is not a directory: {parent}")

    existed = path.exists()
    path.write_text(content, encoding="utf-8")
    return {
        "path": str(path),
        "bytes_written": len(content.encode("utf-8")),
        "created": not existed,
    }


# ------------------------------------------------------------
# Registration
# ------------------------------------------------------------


def _schema(
    properties: dict[str, Any],
    required: tuple[str, ...] = (),
) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = list(required)
    return schema


def register_builtin_tools(
    mcp: MCPServerManager,
    *,
    root: str | Path | None = None,
) -> None:
    """Register the in-process ``workspace.*`` tools on ``mcp``.

    Relative paths resolve against ``root`` when supplied (the daemon
    passes its configured workspace), otherwise against the current
    working directory at call time.
    """

    root_path = Path(root).resolve() if root is not None else None
    tools: list[dict[str, Any]] = [
        {
            "name": "workspace.list_files",
            "description": (
                "List files and directories under a path (default: current "
                "working directory). Supports glob patterns and optional "
                f"recursion; returns at most {BUILTIN_LIST_MAX_ENTRIES} "
                "entries and skips common dependency/VCS directories. "
                "Read-only."
            ),
            "inputSchema": _schema(
                {
                    "path": {
                        "type": "string",
                        "description": (
                            "Directory to list; relative paths resolve "
                            "against the current working directory."
                        ),
                    },
                    "pattern": {
                        "type": "string",
                        "description": (
                            "Optional glob pattern (default '*'). Matches "
                            "file names, or relative paths when it "
                            "contains '/'."
                        ),
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": (
                            "Descend into subdirectories (default true)."
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "description": (
                            "Maximum entries to return (default and cap: "
                            f"{BUILTIN_LIST_MAX_ENTRIES})."
                        ),
                    },
                }
            ),
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "workspace.read_file",
            "description": (
                "Read a UTF-8 text file from the workspace with 1-based "
                "line pagination. Returns JSON with the requested line "
                "range, total line count, and whether output was clipped. "
                f"Capped at {BUILTIN_READ_MAX_LINES} lines and "
                f"{BUILTIN_READ_MAX_CHARS} characters per call. Read-only."
            ),
            "inputSchema": _schema(
                {
                    "path": {
                        "type": "string",
                        "description": (
                            "File to read; relative paths resolve against "
                            "the current working directory."
                        ),
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "First line to return (default 1).",
                    },
                    "max_lines": {
                        "type": "integer",
                        "description": (
                            "Maximum lines to return (default and cap: "
                            f"{BUILTIN_READ_MAX_LINES})."
                        ),
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": (
                            "Maximum characters of content to return "
                            "(default and cap: "
                            f"{BUILTIN_READ_MAX_CHARS})."
                        ),
                    },
                },
                required=("path",),
            ),
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "workspace.search_files",
            "description": (
                "Case-insensitive literal text search across files under "
                "a path. Returns matching file paths, 1-based line numbers, "
                "and clipped line text. Skips binary files, common "
                "dependency/VCS directories, and files larger than "
                f"{BUILTIN_SEARCH_MAX_FILE_BYTES} bytes. Read-only."
            ),
            "inputSchema": _schema(
                {
                    "pattern": {
                        "type": "string",
                        "description": "Literal text to search for (case-insensitive).",
                    },
                    "path": {
                        "type": "string",
                        "description": (
                            "File or directory to search (default '.')."
                        ),
                    },
                    "glob": {
                        "type": "string",
                        "description": (
                            "Optional file glob filter (default '*'); "
                            "matches relative path when it contains '/'."
                        ),
                    },
                    "max_results": {
                        "type": "integer",
                        "description": (
                            "Maximum matches to return (default and cap: "
                            f"{BUILTIN_SEARCH_MAX_RESULTS})."
                        ),
                    },
                },
                required=("pattern",),
            ),
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "workspace.write_file",
            "description": (
                "Create or overwrite a UTF-8 text file in the workspace, "
                "creating parent directories by default. MUTATING: this "
                "changes files on disk."
            ),
            "inputSchema": _schema(
                {
                    "path": {
                        "type": "string",
                        "description": (
                            "File to write; relative paths resolve "
                            "against the current working directory."
                        ),
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete text content to write.",
                    },
                    "create_parents": {
                        "type": "boolean",
                        "description": (
                            "Create missing parent directories (default true)."
                        ),
                    },
                },
                required=("path", "content"),
            ),
            "annotations": {"readOnlyHint": False},
        },
    ]

    handlers: dict[str, _Handler] = {
        "workspace.list_files": lambda arguments: _guarded(
            _list_files_payload, arguments, root_path
        ),
        "workspace.read_file": lambda arguments: _guarded(
            _read_file_payload, arguments, root_path
        ),
        "workspace.search_files": lambda arguments: _guarded(
            _search_files_payload, arguments, root_path
        ),
        "workspace.write_file": lambda arguments: _guarded(
            _write_file_payload, arguments, root_path
        ),
    }

    mcp.register_local_tools("workspace", tools, handlers)

    _logger.info(
        "Registered built-in workspace tools.",
        extra={
            "event": "builtin_tools_registered",
            "tool_count": len(tools),
            "tools": [tool["name"] for tool in tools],
        },
    )
