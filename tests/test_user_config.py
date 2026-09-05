from __future__ import annotations

import pytest

from mcpeanut.config import user as user_config


@pytest.fixture(autouse=True)
def isolated_user_config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(user_config.USER_CONFIG_DIR_ENV_VAR, str(tmp_path))


def test_set_servers_file_rejects_a_path_that_does_not_exist():
    """Regression lock: set_user_setting() used to persist any
    string with no validation at all — a typo'd or since-deleted
    path only surfaced later, opaquely, the next time a bare
    `mcpeanut` invocation tried to auto-load it."""

    with pytest.raises(ValueError, match="is not a file"):
        user_config.set_user_setting(
            "servers-file", "/definitely/does/not/exist.json"
        )

    assert user_config.get_user_setting("servers-file") is None


def test_set_servers_file_accepts_an_existing_file(tmp_path):

    servers_file = tmp_path / "servers.json"
    servers_file.write_text("{}", encoding="utf-8")

    user_config.set_user_setting("servers-file", str(servers_file))

    assert user_config.get_user_setting("servers-file") == str(servers_file)


def test_set_rejects_an_empty_value(tmp_path):

    servers_file = tmp_path / "servers.json"
    servers_file.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="cannot be empty"):
        user_config.set_user_setting("servers-file", "   ")


def test_unset_removes_a_previously_set_value(tmp_path):

    servers_file = tmp_path / "servers.json"
    servers_file.write_text("{}", encoding="utf-8")

    user_config.set_user_setting("servers-file", str(servers_file))

    assert user_config.unset_user_setting("servers-file") is True
    assert user_config.get_user_setting("servers-file") is None
    assert user_config.unset_user_setting("servers-file") is False
