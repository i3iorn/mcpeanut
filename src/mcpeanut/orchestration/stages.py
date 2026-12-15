"""Construction of the orchestrator's per-role provider clients.

Role definitions come from ``llm.<role>`` sections in mcpeanut.yaml
(see OrchestrationConfig.roles). This factory resolves each role's
model (falling back to the session default when empty), resolves
context/output limits (explicit CLI overrides win over per-role
config), and shares one client when roles resolve to identical
settings. Sharing matters beyond tidiness: for llama.cpp every
construction loads the GGUF into memory, so identical role clients
would mean one full model load per role at startup.

The orchestrator keeps the role *objects* (Planner, ToolMatcher,
Synthesizer, optional Verifier); this factory only builds — and
rebuilds, all at once, when an interactive ``/model`` or
``/provider`` switch repoints the pipeline — their providers.
"""

from __future__ import annotations

from peanut_providers import ModelSettings, ProviderClient, create_provider

from ..config import OrchestrationConfig


CORE_STAGES = ("planner", "tool_matcher", "synthesizer")
STAGE_NAMES = CORE_STAGES  # backwards-compatible alias


class StageProviders:
    """Builds and rebuilds every configured role's provider client."""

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
        self._cache: dict[
            tuple[str, str, int, int, float | None], ProviderClient
        ] = {}

        self._roles = {
            role.name: role for role in config.active_roles()
        }
        missing = [name for name in CORE_STAGES if name not in self._roles]
        if missing:
            raise ValueError(
                "Orchestration requires enabled roles in mcpeanut.yaml: "
                + ", ".join(missing)
            )

        # Resolved per-role limits, remembered so switch() rebuilds
        # each role with its own limits instead of collapsing them.
        self._limits: dict[str, tuple[int, int]] = {
            name: self._resolve_limits(
                context_length,
                role.context_length,
                max_output_tokens,
                role.max_output_tokens,
            )
            for name, role in self._roles.items()
        }

    @property
    def role_names(self) -> tuple[str, ...]:
        return tuple(self._roles)

    def limits(self, stage: str) -> tuple[int, int]:
        """Resolved (context_length, max_output_tokens) for one role."""

        return self._limits[stage]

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
        """The client for one role, at its startup-resolved settings."""

        role = self._roles[stage]
        return self._create(
            provider=self._provider,
            model=self._startup_model(stage),
            limits=self._limits[stage],
            temperature=self._temperature_for(role),
        )

    def _temperature_for(self, role) -> float | None:
        if role.temperature is not None:
            return role.temperature
        return self._config.temperature

    def switch(
        self,
        provider_name: str,
        model: str,
        *,
        preserve_configured_models: bool = False,
    ) -> dict[str, ProviderClient]:
        """Rebuild every enabled role on ``provider_name``/``model``.

        Each role keeps its resolved limits; roles landing on
        identical settings still share one client through the
        (cleared) cache. With ``preserve_configured_models`` true, a
        role with its own pinned model keeps that model (used for
        same-provider ``/model`` switches so a specialist assignment
        isn't silently collapsed). Returns the new client per role name.
        """

        self._provider = provider_name
        self._cache.clear()

        clients: dict[str, ProviderClient] = {}
        for stage, role in self._roles.items():
            chosen_model = (
                role.model or model
                if preserve_configured_models
                else model
            )
            clients[stage] = self._create(
                provider=provider_name,
                model=chosen_model,
                limits=self._limits[stage],
                temperature=self._temperature_for(role),
            )
        return clients

    def _startup_model(self, stage: str) -> str:
        if stage not in self._roles:
            raise KeyError(f"unknown orchestration role: {stage!r}")
        role_model = self._roles[stage].model
        return role_model or self._default_model

    def _create(
        self,
        *,
        provider: str,
        model: str,
        limits: tuple[int, int],
        temperature: float | None,
    ) -> ProviderClient:
        context_length, max_output_tokens = limits
        key = (
            provider,
            model,
            context_length,
            max_output_tokens,
            temperature,
        )

        cached = self._cache.get(key)
        if cached is not None:
            return cached

        settings = ModelSettings(
            model=model,
            context_length=context_length,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )

        client = create_provider(provider, settings)
        self._cache[key] = client
        return client
