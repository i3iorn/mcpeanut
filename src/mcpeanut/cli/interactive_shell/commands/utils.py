from __future__ import annotations

import shlex

from mcpeanut.cli.interactive_shell.commands import InteractiveCommand, COMMAND_REGISTRY


def parse_command_line(
    line: str,
) -> tuple[str, list[str]]:
    """
    Parse an interactive command line.

    Uses shell-style quoting, so these work:

        /model llama3.2
        /model "llama 3.2"
        /feedback 5 "very helpful response"
    """
    parts = shlex.split(line)

    if not parts:
        return "", []

    command = parts[0]

    if not command.startswith("/"):
        return "", []

    return command, parts[1:]


def find_command(
    name_or_alias: str,
) -> InteractiveCommand | None:
    """Find a registered command by name or alias."""
    for command in COMMAND_REGISTRY:
        if command.matches(name_or_alias):
            return command

    return None
