from __future__ import annotations

import json

import mcpeanut.cli.base as cli_base
from mcpeanut.cli.interactive_shell.commands._commands import reload_fn
from mcpeanut.cli.interactive_shell.commands.input import CommandInput


def build_input(**overrides) -> CommandInput:
    from mcpeanut.providers import create_provider
    from mcpeanut.providers.settings import ModelSettings

    defaults = dict(
        prompt="/reload",
        last_answer=None,
        provider=create_provider("ollama", ModelSettings(model="model-a", context_length=1024, max_output_tokens=256)),
        tools=None,
        columns=80,
        context_length=1024,
        max_output_tokens=256,
        feedback_sink=None,
        args=[],
        parameters={},
    )
    defaults.update(overrides)
    return CommandInput(**defaults)


def test_reload_with_no_servers_file_configured_does_not_crash(monkeypatch):
    """Regression: reload_fn used to pass RESOLVED_SERVER_FILE
    straight to load_server_configs() with no None-check — a
    session started without --servers-file/--server/--remote (and
    with no persisted default) crashed on Path(None) instead of
    reporting a clear message."""

    monkeypatch.setattr(cli_base, "_RESOLVED_SERVER_FILE", None)

    result = reload_fn(build_input())

    assert result.error is None
    assert "no servers file" in result.message[0].lower()
    assert result.state.server_configs is None


def test_reload_puts_loaded_configs_in_state_for_the_session(monkeypatch, tmp_path):
    """reload_fn hands the loaded configs to InteractiveSession via
    the typed `state.server_configs` field; the dict side-channel
    whose wrong-key mismatch made /reload a silent no-op is gone."""

    servers_file = tmp_path / "servers.json"
    servers_file.write_text(
        json.dumps({"servers": [{"name": "local", "command": "python"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli_base, "_RESOLVED_SERVER_FILE", str(servers_file))

    result = reload_fn(build_input())

    assert result.error is None
    assert result.state.server_configs is not None
    assert [c.name for c in result.state.server_configs] == ["local"]
    assert "Reloaded 1 server(s)" in result.message[0]


def test_reload_with_a_bad_servers_file_reports_an_error_not_a_crash(monkeypatch, tmp_path):

    servers_file = tmp_path / "servers.json"
    servers_file.write_text("not valid json", encoding="utf-8")
    monkeypatch.setattr(cli_base, "_RESOLVED_SERVER_FILE", str(servers_file))

    result = reload_fn(build_input())

    assert result.error is not None
    assert result.state.server_configs is None
