from __future__ import annotations

import os
from pathlib import Path

import pytest

# The shipped mcpeanut.yaml lives inside the package itself, so
# that it resolves identically from a checkout and an install.
PACKAGED_CONFIG_DIR = (
    Path(__file__).resolve().parents[1] / "src" / "mcpeanut" / "config"
)


@pytest.fixture(autouse=True)
def _isolate_runtime(tmp_path, monkeypatch):
    """Point config and log output somewhere predictable.

    `config/_loader.resolve_config_dir` already honours
    MCPEANUT_CONFIG_DIR, so tests read the checkout's own
    mcpeanut.yaml rather than depending on the working
    directory. Logs go to a temp dir so a test run never writes
    into the checkout.
    """

    monkeypatch.setenv(
        "MCPEANUT_CONFIG_DIR",
        str(PACKAGED_CONFIG_DIR),
    )

    monkeypatch.chdir(tmp_path)

    os.makedirs(tmp_path / "logs", exist_ok=True)
