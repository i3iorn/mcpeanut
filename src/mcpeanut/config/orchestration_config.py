from __future__ import annotations

from dataclasses import dataclass, field

from peanut_logging import LoggingConfig

from .logging_config import load_logging_config
from .runtime import (
    DEFAULT_TEMPERATURE,
    _LLM,
    _PIPELINE_SECTION,
    _LLM_PLANNER,
    _LLM_TOOL_MATCHER,
    _LLM_SYNTHESIZER,
    _require,
)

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
class RoleConfig:
    """One model-backed pipeline role, declared in mcpeanut.yaml."""

    name: str
    model: str
    context_length: int
    max_output_tokens: int
    tools: tuple[str, ...] = ()
    enabled: bool = True
    temperature: float | None = None


def _load_role_configs() -> tuple[RoleConfig, ...]:
    """Build role specs from the llm.<role> sections of mcpeanut.yaml.

    Any mapping section under ``llm`` that declares a ``model`` key is
    treated as a role; this keeps adding a role a config + implementation
    change instead of touching every field list in the config layer.
    """

    roles: list[RoleConfig] = []
    for name, section in _LLM.items():
        if name == "default" or not isinstance(section, dict) or "model" not in section:
            continue
        tools_raw = section.get("tools", [])
        if not isinstance(tools_raw, list):
            raise ValueError(f"llm.{name}.tools must be a list of tool names.")
        enabled_raw = section.get("enabled", True)
        if not isinstance(enabled_raw, bool):
            raise ValueError(f"llm.{name}.enabled must be a boolean.")
        temperature_raw = section.get("temperature")
        if temperature_raw is not None and not (
            isinstance(temperature_raw, (int, float))
            and not isinstance(temperature_raw, bool)
            and 0.0 <= float(temperature_raw) <= 2.0
        ):
            raise ValueError(
                f"llm.{name}.temperature must be between 0 and 2, or null."
            )
        roles.append(
            RoleConfig(
                name=name,
                model=_require(section, "model", f"llm.{name}"),
                context_length=_require(
                    section, "context_length", f"llm.{name}"
                ),
                max_output_tokens=_require(
                    section, "max_output_tokens", f"llm.{name}"
                ),
                tools=tuple(str(tool) for tool in tools_raw),
                enabled=enabled_raw,
                temperature=(
                    float(temperature_raw)
                    if temperature_raw is not None
                    else None
                ),
            )
        )
    return tuple(roles)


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

    gatekeeper_confidence_threshold: float = float(
        _require(
            _PIPELINE_SECTION,
            "gatekeeper_confidence_threshold",
            "pipeline",
        )
    )

    matcher_tool_limit: int = _require(
        _PIPELINE_SECTION, "matcher_tool_limit", "pipeline"
    )

    lesson_max_injected: int = _require(
        _PIPELINE_SECTION, "lesson_max_injected", "pipeline"
    )
    lesson_context_chars: int = _require(
        _PIPELINE_SECTION, "lesson_context_chars", "pipeline"
    )
    lesson_max_age_days: float = _require(
        _PIPELINE_SECTION, "lesson_max_age_days", "pipeline"
    )

    lessons_file: str = _require(
        _PIPELINE_SECTION, "lessons_file", "pipeline"
    )

    temperature: float | None = DEFAULT_TEMPERATURE

    roles: tuple[RoleConfig, ...] = field(default_factory=_load_role_configs)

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

        if not 0.0 <= self.gatekeeper_confidence_threshold <= 1.0:
            raise ValueError(
                "gatekeeper_confidence_threshold must be between 0 and 1."
            )

        if self.matcher_tool_limit <= 0:
            raise ValueError("matcher_tool_limit must be greater than zero.")

        if self.lesson_max_injected <= 0:
            raise ValueError("lesson_max_injected must be greater than zero.")

        if self.lesson_context_chars <= 0:
            raise ValueError("lesson_context_chars must be greater than zero.")

        if self.lesson_max_age_days <= 0:
            raise ValueError("lesson_max_age_days must be greater than zero.")

        if self.temperature is not None and not (
            0.0 <= self.temperature <= 2.0
        ):
            raise ValueError("temperature must be between 0.0 and 2.0, or None.")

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

        for role in self.roles:
            if role.context_length <= 0 or role.max_output_tokens <= 0:
                raise ValueError(
                    f"llm.{role.name} limits must be greater than zero."
                )

    def role(self, name: str) -> RoleConfig:
        """Effective role spec, honouring legacy explicit field kwargs."""

        raw = next(
            (role for role in self.roles if role.name == name),
            None,
        )
        if raw is None:
            raise KeyError(f"unknown orchestration role: {name!r}")

        if name == "planner":
            model = self.planner_model
            context_length = self.planner_context_length
            max_output_tokens = self.planner_max_output_tokens
        elif name == "tool_matcher":
            model = self.tool_matcher_model
            context_length = self.tool_matcher_context_length
            max_output_tokens = self.tool_matcher_max_output_tokens
        elif name == "synthesizer":
            model = self.synthesizer_model
            context_length = self.synthesizer_context_length
            max_output_tokens = self.synthesizer_max_output_tokens
        else:
            model = raw.model
            context_length = raw.context_length
            max_output_tokens = raw.max_output_tokens

        return RoleConfig(
            name=raw.name,
            model=model,
            context_length=context_length,
            max_output_tokens=max_output_tokens,
            tools=raw.tools,
            enabled=raw.enabled,
            temperature=raw.temperature,
        )

    def active_roles(self) -> tuple[RoleConfig, ...]:
        """Every enabled role, in config order."""

        return tuple(
            self.role(spec.name) for spec in self.roles if spec.enabled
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
