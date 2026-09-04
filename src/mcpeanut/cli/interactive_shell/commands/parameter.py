from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CommandParameter:
    """
    Definition of an interactive command parameter.

    Example:

        CommandParameter("model", required=True)
    """

    name: str
    description: str = ""
    required: bool = False
    default: str | None = None

    def __str__(self):
        return self.name
