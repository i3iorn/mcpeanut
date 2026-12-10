from .result import CommandResult, CommandState
from .registry import COMMAND_REGISTRY
from .parameter import CommandParameter
from ._command import InteractiveCommand
from .input import CommandInput

# Importing these is what populates COMMAND_REGISTRY: constructing
# an InteractiveCommand registers it via __post_init__, so the
# import is load-bearing even though most callers only ever reach
# for COMMAND_REGISTRY. Naming each one explicitly (rather than the
# `import *` this used to use) keeps that side effect visible, lets
# a linter see the names, and makes it obvious which commands the
# shell ships with.
from ._commands import (
    clear_command,
    feedback_command,
    help_command,
    model_command,
    models_command,
    provider_command,
    providers_command,
    quit_command,
    reload_command,
    tools_command,
)

__all__ = [
    "CommandInput",
    "CommandParameter",
    "CommandResult",
    "CommandState",
    "COMMAND_REGISTRY",
    "InteractiveCommand",
    "clear_command",
    "feedback_command",
    "help_command",
    "model_command",
    "models_command",
    "provider_command",
    "providers_command",
    "quit_command",
    "reload_command",
    "tools_command",
]
