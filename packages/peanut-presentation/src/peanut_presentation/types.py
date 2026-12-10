from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class Tool(Protocol):
    name: str
    description: str | None


class Command(Protocol):
    name: str
    description: str
    aliases: Sequence[str]


@dataclass(frozen=True)
class TerminalSize:
    columns: int
    rows: int