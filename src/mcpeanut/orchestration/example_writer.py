from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from ..agent.messages import ConversationMessage, NeutralToolCall
from ..agent.tools import ToolDefinition
from .models import PlanStep


class ToolMatcherTrainingWriter:
    """
    Appends one JSONL training example per tool-matcher turn that
    actually proposed a tool call, for later fine-tuning of a
    dedicated tool-matching model.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        *,
        step: PlanStep,
        messages: list[ConversationMessage],
        available_tools: Sequence[ToolDefinition],
        response: NeutralToolCall | None,
        attempt: int,
    ) -> None:
        """
        Record one tool-matcher turn.

        Only a turn that proposed a call is useful training signal
        for a tool-matching model: an empty response is a failure
        mode to fix in the matcher's own prompt, not something to
        fine-tune towards, so it's skipped rather than recorded.

        `step` and `attempt` are recorded alongside the example
        (not folded into the training messages themselves) so a
        later pass over the file can filter out steps that never
        converged to a successful call, without needing to
        cross-reference this file against separate run logs.
        """

        if response is None:
            return

        # `messages` already has the matcher's reply appended by
        # the time this is called (ToolMatcher.propose() appends
        # before returning), so messages[-1] is that assistant
        # turn, not the prompt that produced it. Find the last
        # user turn instead — reaching for [-1] here would record
        # an empty "user" message every time, since a tool-calling
        # reply has no text content.
        user_messages = [m for m in messages if m["role"] == "user"]

        if not user_messages:
            return

        example = {
            "step": step.description,
            "attempt": attempt,
            "tools": [tool.to_dict() for tool in available_tools],
            "messages": [
                {
                    "role": "user",
                    "content": user_messages[-1]["content"],
                },
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": response.name,
                                "arguments": json.dumps(
                                    response.arguments,
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                },
            ],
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
