from __future__ import annotations

from typing import Protocol

from peanut_core.stop import StopRequest


class AgentRunnerProtocol(Protocol):
    """Minimal interface for the interactive session — only what
    InteractiveSession actually calls (run, with_new_model)."""

    def run(
        self,
        prompt: str,
        *,
        stop: StopRequest | None = None,
    ) -> str:
        ...

    def with_new_model(self, requested_model: str) -> "AgentRunnerProtocol":
        ...
