from __future__ import annotations

from dataclasses import dataclass

from mcpeanut.config import (
    DEFAULT_BUDGET_WARNING_ITERS,
    DEFAULT_MAX_EMPTY_RETRIES,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_NO_PROGRESS_LIMIT,
)
from peanut_logging import get_logger

_logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Runtime configuration for an MCPeanut runner."""

    max_iterations: int = DEFAULT_MAX_ITERATIONS
    max_empty_retries: int = DEFAULT_MAX_EMPTY_RETRIES
    no_progress_limit: int = DEFAULT_NO_PROGRESS_LIMIT
    budget_warning_iters: int = DEFAULT_BUDGET_WARNING_ITERS

    def __post_init__(self) -> None:

        for field_name in (
            "max_iterations",
            "max_empty_retries",
            "no_progress_limit",
            "budget_warning_iters",
        ):
            value = getattr(self, field_name)
            if value <= 0:
                _logger.error(
                    "Invalid runner configuration.",
                    extra={
                        "event": "agent_config_invalid",
                        field_name: value,
                    },
                )
                raise ValueError(
                    f"{field_name} must be greater than zero."
                )

        _logger.debug(
            "Agent configuration initialized.",
            extra={
                "event": "agent_config_initialized",
                "max_iterations": self.max_iterations,
            },
        )
