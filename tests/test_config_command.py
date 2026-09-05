from __future__ import annotations

import pytest

from mcpeanut.cli.config_command import run_config_command
from mcpeanut.config import user as user_config


@pytest.fixture(autouse=True)
def isolated_user_config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(user_config.USER_CONFIG_DIR_ENV_VAR, str(tmp_path))


def test_set_and_get_a_valid_option(tmp_path, capsys):

    servers_file = tmp_path / "servers.json"
    servers_file.write_text("{}", encoding="utf-8")

    exit_code = run_config_command(["set", "servers-file", str(servers_file)])

    assert exit_code == 0
    assert "Set 'servers-file'" in capsys.readouterr().out

    exit_code = run_config_command(["get", "servers-file"])

    assert exit_code == 0
    assert str(servers_file) in capsys.readouterr().out


def test_get_an_unset_option_reports_it_and_returns_nonzero(capsys):

    exit_code = run_config_command(["get", "servers-file"])

    assert exit_code == 1
    assert "is not set" in capsys.readouterr().out


def test_set_with_an_invalid_path_exits_nonzero_via_parser_error(tmp_path):
    """run_config_command routes set_user_setting()'s ValueError
    through parser.error(), which argparse turns into sys.exit(2) —
    that must actually happen, not be swallowed."""

    with pytest.raises(SystemExit) as exc_info:
        run_config_command(["set", "servers-file", "/does/not/exist.json"])

    assert exc_info.value.code == 2


def test_unset_a_set_option(tmp_path, capsys):

    servers_file = tmp_path / "servers.json"
    servers_file.write_text("{}", encoding="utf-8")
    run_config_command(["set", "servers-file", str(servers_file)])
    capsys.readouterr()

    exit_code = run_config_command(["unset", "servers-file"])

    assert exit_code == 0
    assert "Removed 'servers-file'" in capsys.readouterr().out
    assert user_config.get_user_setting("servers-file") is None


def test_unset_an_option_that_was_never_set(capsys):

    exit_code = run_config_command(["unset", "servers-file"])

    assert exit_code == 0
    assert "was not set" in capsys.readouterr().out


def test_list_shows_every_known_option(capsys):

    exit_code = run_config_command(["list"])

    assert exit_code == 0
    assert "servers-file" in capsys.readouterr().out


def test_an_unknown_key_is_rejected_by_argparse_choices():
    """`key` is constrained via argparse `choices`, so an unknown
    option name never reaches set_user_setting() at all."""

    with pytest.raises(SystemExit) as exc_info:
        run_config_command(["set", "bogus-option", "value"])

    assert exc_info.value.code == 2
