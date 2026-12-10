"""Construction of the orchestrator's per-stage provider clients.

This owns the mechanics that used to be inlined in
``Orchestrator.__init__``: resolving each stage's model (its
config role model, or the session default when unset), resolving
context/output limits (explicit CLI overrides win over per-stage
config), and sharing one client when stages resolve to identical
settings. Sharing matters beyond tidiness: for llama.cpp every
construction loads the GGUF into memory, so three identical
stage clients meant three full model loads at startup.

The orchestrator keeps the stage *objects* (Planner, ToolMatcher,
Synthesizer); this factory only gets their providers built — and
rebuilt, all at once, when an interactive ``/model`` or
``/provider`` switch repoints every stage at a new provider/model
while preserving each stage's own limits.
"""

from __future__ import annotations

from peanut_providers import ModelSettings, ProviderClient, create_provider

from ..config import OrchestrationConfig


STAGE_NAMES = ("planner", "tool_matcher", "synthesizer")


class StageProviders:
    """Builds and rebuilds the planner/matcher/synthesizer clients."""

    def __init__(
        self,
        *,
        provider: str,
        default_model: str,
        config: OrchestrationConfig,
        context_length: int | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        self._config = config
        self._default_model = default_model
        self._provider = provider
        self._cache: dict[tuple[str, str, int, int], ProviderClient] = {}

        # Resolved per-stage limits, remembered so switch() rebuilds
        # each stage with its own limits instead of collapsing them.
        self._limits: dict[str, tuple[int, int]] = {
            "planner": self._resolve_limits(
                context_length,
                config.planner_context_length,
                max_output_tokens,
                config.planner_max_output_tokens,
            ),
            "tool_matcher": self._resolve_limits(
                context_length,
                config.tool_matcher_context_length,
                max_output_tokens,
                config.tool_matcher_max_output_tokens,
            ),
            "synthesizer": self._resolve_limits(
                context_length,
                config.synthesizer_context_length,
                max_output_tokens,
                config.synthesizer_max_output_tokens,
            ),
        }

    @staticmethod
    def _resolve_limits(
        context_arg: int | None,
        config_context: int,
        max_arg: int | None,
        config_max: int,
    ) -> tuple[int, int]:
        return (
            context_arg if context_arg is not None else config_context,
            max_arg if max_arg is not None else config_max,
        )

    def client(self, stage: str) -> ProviderClient:
        """The client for one stage, at its startup-resolved settings."""

        return self._create(
            provider=self._provider,
            model=self._startup_model(stage),
            limits=self._limits[stage],
        )

    def switch(
        self, provider_name: str, model: str
    ) -> dict[str, ProviderClient]:
        """Rebuild every stage on ``provider_name``/``model``.

        Each stage keeps its resolved limits; stages landing on
        identical settings still share one client through the
        (cleared) cache. Returns the new client per stage name.
        """

        self._provider = provider_name
        self._cache.clear()

        return {
            stage: self._create(
                provider=provider_name,
                model=model,
                limits=self._limits[stage],
            )
            for stage in STAGE_NAMES
        }

    def _startup_model(self, stage: str) -> str:
        config = self._config
        if stage == "planner":
            return config.resolved_planner_model(self._default_model)
        if stage == "tool_matcher":
            return config.resolved_tool_matcher_model(self._default_model)
        if stage == "synthesizer":
            return config.resolved_synthesizer_model(self._default_model)
        raise KeyError(f"unknown orchestration stage: {stage!r}")

    def _create(
        self,
        *,
        provider: str,
        model: str,
        limits: tuple[int, int],
    ) -> ProviderClient:
        context_length, max_output_tokens = limits
        key = (provider, model, context_length, max_output_tokens)

        cached = self._cache.get(key)
        if cached is not None:
            return cached

        settings = ModelSettings(
            model=model,
            context_length=context_length,
            max_output_tokens=max_output_tokens,
        )

        client = create_provider(provider, settings)
        self._cache[key] = client
        return client
