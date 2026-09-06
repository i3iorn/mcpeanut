from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mcpeanut.utils import CanBeLogged


@dataclass
class CommandResult(CanBeLogged):
    handled: bool
    error: Exception | None = None
    message: list[str] = field(default_factory=list)
    break_loop: bool = False
    pass_to_agent: bool = False
    state: dict[str, Any] = field(default_factory=dict)
