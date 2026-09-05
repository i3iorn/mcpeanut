from __future__ import annotations

import pytest

from mcpeanut.cli.interactive_shell.commands import _command as command_module
from mcpeanut.cli.interactive_shell.commands import CommandResult, InteractiveCommand


@pytest.fixture
def isolated_registry(monkeypatch):
    """
    A fresh, empty registry for the duration of one test.

    InteractiveCommand.__post_init__ mutates the module-global
    COMMAND_REGISTRY it was imported alongside in _command.py;
    patching that name (rather than registry.COMMAND_REGISTRY)
    is what actually redirects construction-time registration,
    since Python resolves the name from _command's own module
    globals at call time.
    """

    fresh: list[InteractiveCommand] = []
    monkeypatch.setattr(command_module, "COMMAND_REGISTRY", fresh)
    return fresh


def noop(_):
    return CommandResult(handled=True)


def test_registration_preserves_definition_order(isolated_registry):
    """The bug this locks in: COMMAND_REGISTRY used to be a set,
    so display order (the startup banner, /help) varied from
    process to process — confirmed by running the same script
    three times and getting three different orderings."""

    InteractiveCommand(name="/first", description="", command=noop)
    InteractiveCommand(name="/second", description="", command=noop)
    InteractiveCommand(name="/third", description="", command=noop)

    assert [c.name for c in isolated_registry] == ["/first", "/second", "/third"]


def test_a_clashing_name_is_rejected(isolated_registry):

    InteractiveCommand(name="/quit", description="", command=noop, aliases=("q",))

    with pytest.raises(ValueError, match="/quit"):
        InteractiveCommand(name="/exit", description="", command=noop, aliases=("q",))

    # The clashing command must not have been registered.
    assert [c.name for c in isolated_registry] == ["/quit"]


def test_a_clashing_alias_against_another_commands_alias_is_rejected(
    isolated_registry,
):

    InteractiveCommand(name="/help", description="", command=noop, aliases=("h",))

    with pytest.raises(ValueError, match="/help"):
        InteractiveCommand(name="/history", description="", command=noop, aliases=("h",))
