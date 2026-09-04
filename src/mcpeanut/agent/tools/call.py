from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A tool invocation requested by the model."""

    name: str
    arguments: dict[str, Any]

    @property
    def signature(self) -> str:
        """Return a stable identity for this tool call."""

        return json.dumps(
            {
                "name": self.name,
                "arguments": self.arguments,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
