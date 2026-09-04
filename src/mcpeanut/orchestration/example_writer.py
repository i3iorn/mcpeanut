from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ToolMatcherTrainingWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        *,
        messages: list[dict[str, Any]],
        tool_call: Any,
    ) -> None:
        if tool_call is None:
            return

        example = {
            "messages": [
                {
                    "role": "user",
                    "content": messages[-1]["content"],
                },
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": tool_call.name,
                                "arguments": json.dumps(
                                    tool_call.arguments,
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                },
            ]
        }

        with self.path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    example,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            f.write("\n")