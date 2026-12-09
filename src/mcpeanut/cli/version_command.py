"""``mcpeanut version`` command entry point."""

from __future__ import annotations

from typing import Optional

from mcpeanut.versioning.cli import run as run_version_cli


def run_version_command(argv: Optional[list[str]] = None) -> int:
    return run_version_cli(argv)
