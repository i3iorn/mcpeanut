from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolate_runtime(tmp_path, monkeypatch):
    """Point config and log output somewhere predictable.

    `config/_loader.resolve_config_dir` already honours
    MCPEANUT_CONFIG_DIR, so tests read the repo's own
    mcpeanut.yaml rather than depending on the working
    directory. Logs go to a temp dir so a test run never writes
    into the checkout.
    """

    monkeypatch.setenv(
        "MCPEANUT_CONFIG_DIR",
        str(REPO_ROOT / "config"),
    )

    monkeypatch.chdir(tmp_path)

    os.makedirs(tmp_path / "logs", exist_ok=True)
