from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._command import InteractiveCommand

COMMAND_REGISTRY: set["InteractiveCommand"] = set()
