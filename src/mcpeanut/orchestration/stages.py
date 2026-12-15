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

import os

from peanut_logging import get_logger
from peanut_providers import ModelSettings, ProviderClient, create_provider

from ..config import OrchestrationConfig

_logger = get_logger("orchestration.stages")


def _model_path_exists(model: str) -> bool:
    if not model.strip():
        return False
    value = os.path.expanduser(model.strip())
    candidates = [value]
    if not os.path.isabs(value):
        candidates.append(os.path.join("models", value))
    return any(os.path.isfile(candidate) for candidate in candidates)


def _normalize_provider(name: str) -> str:
    stripped = name.strip().lower()
    aliases = {
        "llama_cpp": "llama.cpp",
        "llama-cpp": "llama.cpp",
        "llamacpp": "llama.cpp",
        "openai": "openai-compatible",
        "openai_compatible": "openai-compatible",
    }
    return aliases.get(stripped, stripped)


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
        base_url: str | None = None,
    ) -> None:
        self._config = config
        self._default_model = default_model
        self._provider = provider
        self._base_url = base_url
        self._cache: dict[
            tuple[str, str, int, int, float | None, str | None],
            ProviderClient,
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
        """The client for one role, at its startup-resolved settings.

        If a role pins a model that the configured local server does
        not report (or a llama.cpp role path that does not exist), fall
        back to the session default model — so auto-discovered/wizard
        provider choices are not broken by a stale per-role model name
        left in mcpeanut.yaml.
        """

        role = self._roles[stage]
        model = self._startup_model(stage)
        provider_kind = _normalize_provider(self._provider)

        if (
            role.model
            and role.model != self._default_model
            and provider_kind == "llama.cpp"
            and not _model_path_exists(role.model)
        ):
            if _model_path_exists(self._default_model):
                _logger.info(
                    "Pinned role model file is missing; using default.",
                    extra={
                        "event": "role_model_fallback",
                        "stage": stage,
                        "configured_model": role.model,
                        "fallback_model": self._default_model,
                    },
                )
                model = self._default_model

        client = self._create(
            provider=self._provider,
            model=model,
            limits=self._limits[stage],
            temperature=self._temperature_for(role),
        )

        if (
            role.model
            and model == role.model
            and role.model != self._default_model
            and provider_kind in ("ollama", "openai-compatible")
        ):
            available: list[str] = []
            try:
                reported = getattr(client, "models", None)
                if callable(reported):
                    available = list(reported())
                elif reported is not None:
                    available = list(reported)
            except Exception:
                available = []

            if available and model not in available:
                fallback = (
                    self._default_model
                    if self._default_model in available
                    else available[0]
                )
                if fallback and fallback != model:
                    _logger.info(
                        "Pinned role model unavailable on provider; "
                        "using available model.",
                        extra={
                            "event": "role_model_fallback",
                            "stage": stage,
                            "configured_model": model,
                            "fallback_model": fallback,
                        },
                    )
                    client = self._create(
                        provider=self._provider,
                        model=fallback,
                        limits=self._limits[stage],
                        temperature=self._temperature_for(role),
                    )
        return client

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
            self._base_url,
        )

        cached = self._cache.get(key)
        if cached is not None:
            return cached

        settings = ModelSettings(
            model=model,
            context_length=context_length,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            base_url=self._base_url,
        )

        client = create_provider(provider, settings)
        self._cache[key] = client
        return client
