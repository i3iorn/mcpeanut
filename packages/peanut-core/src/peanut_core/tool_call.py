from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A tool invocation requested by the model."""

    name: str
    arguments: dict[str, Any]

    # Correlates this call with the result that answers it. Empty
    # for calls the runner constructs itself rather than receiving
    # from a model.
    id: str = ""

    @property
    def signature(self) -> str:
        """Return a stable identity for this tool call.

        Deliberately excludes `id`. ToolExecutor uses the
        signature to notice a model retrying a call that already
        failed, and ids are unique per call, so including one
        would make every retry look novel and defeat the guard.
        """

        return json.dumps(
            {
                "name": self.name,
                "arguments": self.arguments,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
