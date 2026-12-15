from __future__ import annotations

from dataclasses import dataclass

from mcpeanut.config import (
    DEFAULT_BUDGET_WARNING_ITERS,
    DEFAULT_MAX_EMPTY_RETRIES,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_NO_PROGRESS_LIMIT,
    LESSON_CONTEXT_CHARS,
    LESSON_MAX_AGE_DAYS,
    LESSON_MAX_INJECTED,
    LESSONS_FILE,
    REQUIRE_TOOL_APPROVAL_FOR_MUTATIONS,
    TOOL_ALLOWLIST,
    TOOL_DENYLIST,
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
    lessons_file: str = LESSONS_FILE
    lesson_max_injected: int = LESSON_MAX_INJECTED
    lesson_context_chars: int = LESSON_CONTEXT_CHARS
    lesson_max_age_days: float = LESSON_MAX_AGE_DAYS
    tool_allowlist: tuple[str, ...] = tuple(TOOL_ALLOWLIST)
    tool_denylist: tuple[str, ...] = tuple(TOOL_DENYLIST)
    require_approval_for_mutations: bool = REQUIRE_TOOL_APPROVAL_FOR_MUTATIONS

    def __post_init__(self) -> None:

        for field_name in (
            "max_iterations",
            "max_empty_retries",
            "no_progress_limit",
            "budget_warning_iters",
            "lesson_max_injected",
            "lesson_context_chars",
            "lesson_max_age_days",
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

        for field_name in ("tool_allowlist", "tool_denylist"):
            value = getattr(self, field_name)
            if not isinstance(value, (tuple, list)) or any(
                not isinstance(item, str) for item in value
            ):
                raise ValueError(
                    f"{field_name} must be a sequence of tool names."
                )

        if not isinstance(self.require_approval_for_mutations, bool):
            raise ValueError(
                "require_approval_for_mutations must be a boolean."
            )

        _logger.debug(
            "Agent configuration initialized.",
            extra={
                "event": "agent_config_initialized",
                "max_iterations": self.max_iterations,
            },
        )
