"""Built-in workspace tools: MCPeanut working without external servers."""

from __future__ import annotations

import json

from peanut_mcp import MCPServerManager
from peanut_tools import ToolCall, ToolExecutor, ToolRegistry

from mcpeanut.builtin_tools import register_builtin_tools


def build_executor(tmp_path):
    manager = MCPServerManager()
    register_builtin_tools(manager, root=tmp_path)
    registry = ToolRegistry.from_mcp(manager.list_tools())
    executor = ToolExecutor(mcp=manager, registry=registry)
    return executor, manager, registry


def call_json(executor, name, arguments=None):
    result = executor.execute(
        ToolCall(name=name, arguments=arguments or {})
    )
    assert not result.is_error, result.text
    return json.loads(result.text)


def test_builtin_tools_are_registered_with_read_only_annotations(tmp_path):
    _executor, _manager, registry = build_executor(tmp_path)
    tools = {tool.name: tool for tool in registry.definitions}

    assert set(tools) == {
        "workspace.list_files",
        "workspace.read_file",
        "workspace.search_files",
        "workspace.write_file",
    }
    assert tools["workspace.list_files"].read_only is True
    assert tools["workspace.read_file"].read_only is True
    assert tools["workspace.search_files"].read_only is True
    assert tools["workspace.write_file"].read_only is False


def test_builtin_tools_work_without_external_servers(tmp_path):
    manager = MCPServerManager()
    register_builtin_tools(manager, root=tmp_path)
    (tmp_path / "hello.txt").write_text("hello world\n", encoding="utf-8")

    # Starting a manager with zero external servers is valid now.
    assert manager.start() == []
    tool_names = {tool["name"] for tool in manager.list_tools()}
    assert "workspace.read_file" in tool_names

    result = manager.call_tool(
        "workspace.read_file", {"path": "hello.txt"}
    )
    assert not result.is_error
    payload = json.loads(result.text)
    assert payload["content"] == "hello world\n"

    manager.close(verbose=False)


def test_list_files_honors_patterns_ignored_dirs_and_limit(tmp_path):
    executor, _manager, _registry = build_executor(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# hi\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("x\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "marker").write_text("x\n", encoding="utf-8")

    payload = call_json(
        executor, "workspace.list_files", {"path": ".", "recursive": True}
    )
    paths = [entry["path"] for entry in payload["entries"]]
    assert "README.md" in paths
    assert "src/app.py" in paths
    assert "src" in paths
    assert not any(path.startswith(".git") for path in paths)
    assert not any(path.startswith(".venv") for path in paths)

    only_python = call_json(
        executor,
        "workspace.list_files",
        {"path": ".", "pattern": "*.py"},
    )
    assert [entry["path"] for entry in only_python["entries"]] == [
        "src/app.py"
    ]

    limited = call_json(
        executor,
        "workspace.list_files",
        {"path": ".", "limit": 1},
    )
    assert limited["count"] == 1
    assert limited["truncated"] is True


def test_read_file_supports_line_pagination_and_char_cap(tmp_path):
    executor, _manager, _registry = build_executor(tmp_path)
    (tmp_path / "lines.txt").write_text(
        "one\ntwo\nthree\nfour\n", encoding="utf-8"
    )

    payload = call_json(
        executor,
        "workspace.read_file",
        {"path": "lines.txt", "start_line": 2, "max_lines": 2},
    )
    assert payload["content"] == "two\nthree\n"
    assert payload["start_line"] == 2
    assert payload["end_line"] == 3
    assert payload["total_lines"] == 4
    assert payload["truncated"] is True

    clipped = call_json(
        executor,
        "workspace.read_file",
        {"path": "lines.txt", "max_chars": 4},
    )
    assert clipped["content"] == "one\n"
    assert clipped["truncated"] is True


def test_read_file_reports_errors_for_missing_and_binary_files(tmp_path):
    executor, _manager, _registry = build_executor(tmp_path)
    missing = executor.execute(
        ToolCall(name="workspace.read_file", arguments={"path": "nope.txt"})
    )
    assert missing.is_error
    assert "does not exist" in missing.text

    (tmp_path / "binary.dat").write_bytes(b"\xff\xfe\x00\x00")
    binary = executor.execute(
        ToolCall(name="workspace.read_file", arguments={"path": "binary.dat"})
    )
    assert binary.is_error


def test_search_files_is_case_insensitive_and_filters(tmp_path):
    executor, _manager, _registry = build_executor(tmp_path)
    (tmp_path / "a.py").write_text(
        "def hello():\n    return 'HELLO'\n", encoding="utf-8"
    )
    (tmp_path / "b.txt").write_text("hello text\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "no.py").write_text("hello\n", encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"\x00hello")

    payload = call_json(
        executor, "workspace.search_files", {"pattern": "hello"}
    )
    paths = [match["path"] for match in payload["results"]]
    assert paths == ["a.py", "a.py", "b.txt"]

    only_py = call_json(
        executor,
        "workspace.search_files",
        {"pattern": "hello", "glob": "*.py"},
    )
    assert [match["path"] for match in only_py["results"]] == ["a.py", "a.py"]

    limited = call_json(
        executor,
        "workspace.search_files",
        {"pattern": "hello", "max_results": 1},
    )
    assert limited["count"] == 1
    assert limited["truncated"] is True


def test_write_file_creates_parents_and_overwrites(tmp_path):
    executor, _manager, _registry = build_executor(tmp_path)

    created = call_json(
        executor,
        "workspace.write_file",
        {"path": "nested/dir/out.txt", "content": "first"},
    )
    assert created["created"] is True
    assert created["bytes_written"] == 5
    assert (tmp_path / "nested" / "dir" / "out.txt").read_text(
        encoding="utf-8"
    ) == "first"

    overwritten = call_json(
        executor,
        "workspace.write_file",
        {"path": "nested/dir/out.txt", "content": "second"},
    )
    assert overwritten["created"] is False

    blocked = executor.execute(
        ToolCall(
            name="workspace.write_file",
            arguments={
                "path": "missing/dir/out.txt",
                "content": "x",
                "create_parents": False,
            },
        )
    )
    assert blocked.is_error
    assert "Parent directory does not exist" in blocked.text


def test_write_file_is_treated_as_mutation_by_tool_policy(tmp_path):
    from mcpeanut.tool_policy import ToolPolicy

    executor, _manager, registry = build_executor(tmp_path)
    write_tool = registry.get("workspace.write_file")
    read_tool = registry.get("workspace.read_file")
    policy = ToolPolicy(require_approval_for_mutations=True)

    assert policy.requires_approval(read_tool) is False
    assert policy.requires_approval(write_tool) is True
