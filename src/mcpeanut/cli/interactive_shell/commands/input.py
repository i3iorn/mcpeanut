from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from peanut_providers import ProviderClient


@dataclass
class CommandInput:
    prompt: str
    last_answer: str | None
    tools: Any
    columns: int
    context_length: int
    max_output_tokens: int
    feedback_sink: Any
    provider: ProviderClient

    # Arguments supplied to the interactive command.
    args: list[str] = field(default_factory=list)

    # Named parameters.
    parameters: dict[str, str] = field(default_factory=dict)

    # Conversation history (prompt -> answer turns), for /history.
    turn_history: list[tuple[str, str]] | None = None

    # Provenance of the last answer, for structured feedback records.
    run_id: str = ""
    role: str = ""
    outcome: str = ""
    provider_name: str = ""

    def get(
        self,
        name: str,
        default: str | None = None,
    ) -> str | None:
        """Get a named command parameter."""
        return self.parameters.get(name, default)
