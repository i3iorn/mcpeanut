from __future__ import annotations

import argparse
import json

import pytest

from mcpeanut.cli.base import _build_server_configs
from mcpeanut.config import user as user_config
from peanut_mcp import RemoteServerConfig, StdioServerConfig


class ParserError(Exception):
    pass


class FakeParser:
    """Stands in for argparse.ArgumentParser: _build_server_configs
    only ever calls .error() on it, which real argparse prints and
    then sys.exit(2)s from — raising instead lets tests assert on
    the message without a process exit."""

    def error(self, message: str):
        raise ParserError(message)


def base_args(**overrides) -> argparse.Namespace:
    defaults = dict(
        servers_file=None,
        server=None,
        server_args=None,
        cwd=None,
        remote_servers=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def write_servers_file(tmp_path, name="servers.json"):
    path = tmp_path / name
    path.write_text(
        json.dumps({"servers": [{"name": "from-file", "command": "python"}]})
    )
    return str(path)


@pytest.fixture(autouse=True)
def isolated_user_config_dir(tmp_path, monkeypatch):
    # Keep _build_server_configs' fallback to a persisted
    # servers-file from reading whatever's on the machine actually
    # running these tests.
    monkeypatch.setenv(user_config.USER_CONFIG_DIR_ENV_VAR, str(tmp_path / "user-config"))


def test_servers_file_takes_priority_over_server(tmp_path):
    """Documented precedence: --servers-file wins over --server/
    --server-arg/--cwd when both are given."""

    path = write_servers_file(tmp_path)
    args = base_args(servers_file=path, server="python", server_args=["ignored.py"])

    configs = _build_server_configs(args, FakeParser())

    assert len(configs) == 1
    assert configs[0].name == "from-file"


def test_server_alone_builds_a_local_stdio_config():

    args = base_args(server="python", server_args=["server.py"], cwd="/tmp")

    (config,) = _build_server_configs(args, FakeParser())

    assert isinstance(config, StdioServerConfig)
    assert config.name == "local"
    assert config.command == "python"
    assert config.args == ["server.py"]
    assert config.cwd == "/tmp"


def test_server_arg_without_server_is_rejected():

    args = base_args(server_args=["x"])

    with pytest.raises(ParserError, match="require --server"):
        _build_server_configs(args, FakeParser())


def test_cwd_without_server_is_rejected():

    args = base_args(cwd="/tmp")

    with pytest.raises(ParserError, match="require --server"):
        _build_server_configs(args, FakeParser())


def test_no_server_flags_and_no_persisted_setting_uses_builtin_tools_only():
    import mcpeanut.cli.base as cli_base

    cli_base._RESOLVED_SERVER_FILE = "stale.json"
    args = base_args()

    configs = _build_server_configs(args, FakeParser())

    assert configs == []
    assert cli_base.get_resolved_server_file() is None


def test_falls_back_to_the_persisted_servers_file_when_nothing_else_is_given(
    tmp_path,
):

    path = write_servers_file(tmp_path)
    user_config.set_user_setting("servers-file", path)

    args = base_args()

    configs = _build_server_configs(args, FakeParser())

    assert len(configs) == 1
    assert configs[0].name == "from-file"


def test_explicit_server_flags_bypass_the_persisted_setting(tmp_path):
    """The persisted servers-file is only a fallback for when NO
    server-related flag was given at all — an explicit --server
    must not be silently overridden by it."""

    persisted_path = write_servers_file(tmp_path, name="persisted.json")
    user_config.set_user_setting("servers-file", persisted_path)

    args = base_args(server="python")

    (config,) = _build_server_configs(args, FakeParser())

    assert config.name == "local"


def test_remote_is_layered_on_top_of_server():

    args = base_args(server="python", remote_servers=["search=https://example.com/mcp"])

    configs = _build_server_configs(args, FakeParser())

    names = {c.name for c in configs}
    assert names == {"local", "search"}

    remote = next(c for c in configs if isinstance(c, RemoteServerConfig))
    assert remote.url == "https://example.com/mcp"


def test_remote_alone_is_enough_with_no_local_server():

    args = base_args(remote_servers=["search=https://example.com/mcp"])

    (config,) = _build_server_configs(args, FakeParser())

    assert isinstance(config, RemoteServerConfig)


def test_a_malformed_remote_entry_is_rejected():

    args = base_args(remote_servers=["not-name-equals-url"])

    with pytest.raises(ParserError, match=r"--remote must be NAME=URL"):
        _build_server_configs(args, FakeParser())


def test_a_remote_entry_missing_a_url_is_rejected():

    args = base_args(remote_servers=["search="])

    with pytest.raises(ParserError, match=r"--remote must be NAME=URL"):
        _build_server_configs(args, FakeParser())
