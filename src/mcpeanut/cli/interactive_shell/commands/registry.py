from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._command import InteractiveCommand

# A list, not a set: display order (the startup banner, /help) must
# be deterministic and match definition order in _commands.py.
# A set here previously hashed each InteractiveCommand on its full
# field tuple, including the `command` callable (hashed by id()),
# so iteration order changed from run to run.
COMMAND_REGISTRY: list["InteractiveCommand"] = []
