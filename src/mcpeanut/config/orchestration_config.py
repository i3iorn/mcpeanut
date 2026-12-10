from __future__ import annotations

from dataclasses import dataclass, field

from peanut_logging import LoggingConfig

from .logging_config import load_logging_config
from .runtime import _PIPELINE_SECTION, _LLM_PLANNER, _LLM_TOOL_MATCHER, _LLM_SYNTHESIZER, _require

# ============================================================
# Orchestration pipeline
# ============================================================
#
# Every knob the orchestration harness exposes (Part 2 of
# multi-stage orchestration pipeline). Model/token
# settings come from mcpeanut.yaml's "llm.planner" /
# "llm.tool_matcher" / "llm.synthesizer" sections; control-flow
# settings (retries, replans, parallelism) come from its
# "pipeline" section.
#

@dataclass(frozen=True, slots=True)
class OrchestrationConfig:
    """Runtime configuration for the multi-model orchestration pipeline."""

    planner_model: str = _require(
        _LLM_PLANNER, "model", "llm.planner"
    )
    tool_matcher_model: str = _require(
        _LLM_TOOL_MATCHER, "model", "llm.tool_matcher"
    )
    synthesizer_model: str = _require(
        _LLM_SYNTHESIZER, "model", "llm.synthesizer"
    )

    planner_context_length: int = _require(
        _LLM_PLANNER, "context_length", "llm.planner"
    )
    tool_matcher_context_length: int = _require(
        _LLM_TOOL_MATCHER, "context_length", "llm.tool_matcher"
    )
    synthesizer_context_length: int = _require(
        _LLM_SYNTHESIZER, "context_length", "llm.synthesizer"
    )

    planner_max_output_tokens: int = _require(
        _LLM_PLANNER, "max_output_tokens", "llm.planner"
    )
    tool_matcher_max_output_tokens: int = _require(
        _LLM_TOOL_MATCHER, "max_output_tokens", "llm.tool_matcher"
    )
    synthesizer_max_output_tokens: int = _require(
        _LLM_SYNTHESIZER, "max_output_tokens", "llm.synthesizer"
    )

    max_plan_steps: int = _require(
        _PIPELINE_SECTION, "max_plan_steps", "pipeline"
    )
    max_planner_retries: int = _require(
        _PIPELINE_SECTION, "max_planner_retries", "pipeline"
    )

    max_step_retries: int = _require(
        _PIPELINE_SECTION, "max_step_retries", "pipeline"
    )

    max_replans: int = _require(
        _PIPELINE_SECTION, "max_replans", "pipeline"
    )

    context_max_chars: int = _require(
        _PIPELINE_SECTION, "context_max_chars", "pipeline"
    )

    parallel_workers: int = _require(
        _PIPELINE_SECTION, "parallel_workers", "pipeline"
    )

    logging: LoggingConfig = field(default_factory=load_logging_config)

    def __post_init__(self) -> None:

        if self.max_plan_steps <= 0:
            raise ValueError(
                "max_plan_steps must be greater than zero."
            )

        if self.max_planner_retries < 0:
            raise ValueError(
                "max_planner_retries cannot be negative."
            )

        if self.max_step_retries < 0:
            raise ValueError(
                "max_step_retries cannot be negative."
            )

        if self.max_replans < 0:
            raise ValueError(
                "max_replans cannot be negative."
            )

        if self.context_max_chars <= 0:
            raise ValueError(
                "context_max_chars must be greater than zero."
            )

        if self.parallel_workers <= 0:
            raise ValueError(
                "parallel_workers must be greater than zero."
            )

        for name, value in (
            ("planner_context_length", self.planner_context_length),
            (
                "tool_matcher_context_length",
                self.tool_matcher_context_length,
            ),
            (
                "synthesizer_context_length",
                self.synthesizer_context_length,
            ),
            ("planner_max_output_tokens", self.planner_max_output_tokens),
            (
                "tool_matcher_max_output_tokens",
                self.tool_matcher_max_output_tokens,
            ),
            (
                "synthesizer_max_output_tokens",
                self.synthesizer_max_output_tokens,
            ),
        ):

            if value <= 0:
                raise ValueError(
                    f"{name} must be greater than zero."
                )

    def resolved_planner_model(self, default_model: str) -> str:
        return self.planner_model or default_model

    def resolved_tool_matcher_model(self, default_model: str) -> str:
        return self.tool_matcher_model or default_model

    def resolved_synthesizer_model(self, default_model: str) -> str:
        return self.synthesizer_model or default_model


# Provider construction deliberately does NOT live here. Every
# provider adapter imports this module (e.g. ModelSettings reads
# DEFAULT_REQUEST_TIMEOUT), so a factory here that imports the
# adapters would be a circular import. It lives in
# peanut_providers instead; this module owns only the
# `llm.provider` string, as DEFAULT_PROVIDER above.
