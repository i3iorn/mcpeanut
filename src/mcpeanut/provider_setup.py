"""Resolve the provider/model/base_url used for a CLI run.

Priority:
1. Explicit CLI --provider / --model / --base-url flags (manual).
2. Persisted user configuration when its provider is actually usable.
3. Discovered local model server (Ollama or OpenAI-compatible).
4. Interactive provider setup wizard when nothing was discovered.

The plain and orchestrated loops both receive the resulting
provider/model/base_url values from the CLI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

from peanut_providers import available_providers
from peanut_logging import get_logger

from .config import DEFAULT_MODEL, DEFAULT_PROVIDER
from .local_discovery import DiscoveredProvider, probe_models

_logger = get_logger("provider_setup")


@dataclass(frozen=True, slots=True)
class ProviderSelection:
    provider: str
    model: str
    base_url: str | None = None
    source: str = "configured"
    note: str = ""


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


def _llama_model_exists(model: str) -> bool:
    if not model.strip():
        return False
    value = os.path.expanduser(model.strip())
    candidates = [value]
    if not os.path.isabs(value):
        candidates.append(os.path.join("models", value))
    return any(os.path.isfile(candidate) for candidate in candidates)


def _configured_available(
    provider: str,
    model: str,
    base_url: str | None,
) -> bool:
    normalized = _normalize_provider(provider)
    try:
        known = {name.lower() for name in available_providers()}
    except Exception:
        known = set()
    if known and normalized not in known:
        return False

    if normalized == "llama.cpp":
        return _llama_model_exists(model)

    if normalized in ("ollama", "openai-compatible"):
        models = probe_models(normalized, base_url)
        if not models:
            return False
        return not model or model in models

    return True


def _select_discovered(
    discovered: list[DiscoveredProvider],
    preferred_models: list[str],
) -> tuple[DiscoveredProvider, str] | None:
    if not discovered:
        return None
    for preferred in preferred_models:
        if not preferred:
            continue
        for endpoint in discovered:
            if preferred in endpoint.models:
                return endpoint, preferred
    endpoint = discovered[0]
    if not endpoint.models:
        return None
    return endpoint, endpoint.models[0]


def resolve_provider_selection(
    *,
    explicit_provider: str | None = None,
    explicit_model: str | None = None,
    explicit_base_url: str | None = None,
    user_provider: str | None = None,
    user_model: str | None = None,
    user_base_url: str | None = None,
    default_provider: str = DEFAULT_PROVIDER,
    default_model: str = DEFAULT_MODEL,
    discover_fn: Callable[[], list[DiscoveredProvider]] | None = None,
    wizard_fn: Callable[[], object | None] | None = None,
) -> ProviderSelection | None:
    """Choose the provider/model/base_url for a run.

    ``explicit_*`` are CLI flags; ``user_*`` are persisted settings.
    ``discover_fn`` and ``wizard_fn`` are injectable for tests.
    """

    if discover_fn is None:
        from .local_discovery import discover_local_models

        discover_fn = discover_local_models

    manual_provider = (
        explicit_provider or user_provider or default_provider
    )
    manual_model = explicit_model or user_model or default_model
    if explicit_provider or explicit_model or explicit_base_url:
        manual_base_url = explicit_base_url
        if manual_base_url is None and (
            explicit_provider is None
            or _normalize_provider(explicit_provider)
            == _normalize_provider(user_provider or default_provider)
        ):
            manual_base_url = user_base_url
        selection = ProviderSelection(
            provider=manual_provider,
            model=manual_model,
            base_url=manual_base_url,
            source="explicit",
        )
        _log_selection(selection)
        return selection

    persisted_provider = user_provider or default_provider
    persisted_model = user_model or default_model
    if user_provider or user_model or user_base_url:
        if _configured_available(
            persisted_provider, persisted_model, user_base_url
        ):
            selection = ProviderSelection(
                provider=persisted_provider,
                model=persisted_model,
                base_url=user_base_url,
                source="configured",
            )
            _log_selection(selection)
            return selection
        _logger.info(
            "Persisted provider configuration is unavailable; "
            "trying local discovery.",
            extra={
                "event": "configured_provider_unavailable",
                "provider": persisted_provider,
                "model": persisted_model,
                "base_url": user_base_url,
            },
        )

    try:
        discovered = list(discover_fn())
    except Exception:
        _logger.warning(
            "Local model discovery failed.", exc_info=True
        )
        discovered = []

    chosen = _select_discovered(
        discovered,
        [user_model or "", default_model],
    )
    if chosen is not None:
        endpoint, model = chosen
        selection = ProviderSelection(
            provider=endpoint.provider,
            model=model,
            base_url=endpoint.base_url,
            source="discovered",
            note=(
                f"Using local model '{model}' from {endpoint.label} "
                f"({endpoint.provider} at {endpoint.base_url})."
            ),
        )
        _log_selection(selection)
        return selection

    if wizard_fn is not None:
        result = wizard_fn()
        if result is not None:
            selection = ProviderSelection(
                provider=str(getattr(result, "provider")),
                model=str(getattr(result, "model")),
                base_url=getattr(result, "base_url", None),
                source="wizard",
                note=(
                    f"Configured {getattr(result, 'provider')} "
                    f"with model '{getattr(result, 'model')}'."
                ),
            )
            _log_selection(selection)
            return selection

    _logger.warning(
        "No reachable local model provider found.",
        extra={"event": "no_local_provider_found"},
    )
    return None


def _log_selection(selection: ProviderSelection) -> None:
    _logger.info(
        "Resolved model provider configuration.",
        extra={
            "event": "provider_selection_resolved",
            "provider": selection.provider,
            "model": selection.model,
            "base_url": selection.base_url,
            "source": selection.source,
        },
    )


__all__ = [
    "ProviderSelection",
    "resolve_provider_selection",
]
