from __future__ import annotations

from pathlib import Path

from mcpeanut.config import _loader


def test_config_resolves_without_the_env_var(monkeypatch):
    """Regression lock (#15): the default config directory was
    computed as `Path(__file__).parents[3] / "config"` — a
    repo-relative walk. Installed, that pointed at a nonexistent
    directory beside site-packages, so importing mcpeanut.config
    raised RuntimeError and every entry point (including --help)
    died at startup.

    The shipped mcpeanut.yaml now lives inside the mcpeanut.config
    package, so this resolves identically from a checkout and an
    installed package.
    """

    monkeypatch.delenv(_loader.CONFIG_DIR_ENV_VAR, raising=False)

    config_dir = _loader.resolve_config_dir()

    assert (config_dir / _loader.CONFIG_FILE_NAME).is_file()


def test_the_shipped_config_is_inside_the_package(monkeypatch):
    """It must sit next to the code, not at the repo root — that's
    the property that makes it installable as package data."""

    monkeypatch.delenv(_loader.CONFIG_DIR_ENV_VAR, raising=False)

    assert _loader.resolve_config_dir() == Path(_loader.__file__).resolve().parent


def test_config_loads_without_the_env_var(monkeypatch):

    monkeypatch.delenv(_loader.CONFIG_DIR_ENV_VAR, raising=False)

    raw = _loader.load_raw_config()

    assert "llm" in raw
    assert "display" in raw


def test_env_var_still_overrides_the_packaged_config(tmp_path, monkeypatch):
    """MCPEANUT_CONFIG_DIR remains the escape hatch for pointing an
    installed mcpeanut at an edited copy."""

    (tmp_path / "mcpeanut.yaml").write_text("llm: {}\n", encoding="utf-8")
    monkeypatch.setenv(_loader.CONFIG_DIR_ENV_VAR, str(tmp_path))

    assert _loader.resolve_config_dir() == tmp_path
    assert _loader.load_raw_config() == {"llm": {}}
