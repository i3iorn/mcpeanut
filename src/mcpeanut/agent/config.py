from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from mcpeanut.config import DEFAULT_MAX_ITERATIONS
from mcpeanut.logging import get_logger

Role = Literal["system", "user", "assistant", "tool"]

SYSTEM_ROLE: Role = "system"
USER_ROLE: Role = "user"
ASSISTANT_ROLE: Role = "assistant"
TOOL_ROLE: Role = "tool"

_logger = get_logger(__name__)

@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Runtime configuration for an MCPeanut runner."""

    max_iterations: int = DEFAULT_MAX_ITERATIONS

    def __post_init__(self) -> None:

        if self.max_iterations <= 0:
            _logger.error(
                "Invalid runner configuration.",
                extra={
                    "event": "agent_config_invalid",
                    "max_iterations": self.max_iterations,
                },
            )
            raise ValueError("max_iterations must be greater than zero.")

        _logger.debug(
            "Agent configuration initialized.",
            extra={
                "event": "agent_config_initialized",
                "max_iterations": self.max_iterations,
            },
        )
