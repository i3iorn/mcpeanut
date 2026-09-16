from __future__ import annotations

from collections.abc import Callable

from .protocols import ProviderClient, ProviderMessage
from .settings import ModelSettings

# ============================================================
# Provider registry
# ============================================================
#
# This is the one place that knows which providers exist, and
# the only place allowed to import a provider SDK.
#
# It lives here rather than in mcpeanut.config on purpose: every
# adapter imports mcpeanut.config (for DEFAULT_REQUEST_TIMEOUT
# among others), so a factory sitting in config that imported
# the adapters would be a circular import. config owns the
# `llm.provider` string; turning that string into a client is
# this module's job.
#
# Each entry maps a name to a zero-argument loader, and the SDK
# import happens inside that loader rather than at module scope.
# So `import mcpeanut` never drags in an SDK for a provider the
# user did not select, and a provider whose package is missing
# fails with a clear message at selection time instead of
# breaking the whole CLI at startup.
#


class ProviderError(Exception):
    """Base class for provider selection and construction errors."""


class UnknownProviderError(ProviderError):
    """The requested provider name is not registered."""


class ProviderNotAvailableError(ProviderError):
    """The provider is registered but its package is not installed."""


ProviderFactory = Callable[[ModelSettings], ProviderClient]


def _load_ollama() -> ProviderFactory:

    try:
        from .ollama import OllamaClient
        from .config import ProviderConfig

    except ImportError as exc:
        raise ProviderNotAvailableError(
            "Provider 'ollama' needs the 'ollama' package: "
            "pip install ollama"
        ) from exc

    def build(settings: ModelSettings) -> OllamaClient:
        return OllamaClient(
            ProviderConfig(
                model=settings.model,
                context_length=settings.context_length,
                max_output_tokens=settings.max_output_tokens,
                request_timeout=settings.request_timeout,
                temperature=settings.temperature,
                retry_max_attempts=settings.retry_max_attempts,
                retry_base_delay=settings.retry_base_delay,
            )
        )

    return build

def _load_llama_cpp() -> ProviderFactory:

    try:
        from .llama_cpp import LlamaCppClient, LlamaCppConfig

    except ImportError as exc:
        raise ProviderNotAvailableError(
            "Provider 'ollama' needs the 'ollama' package: "
            "pip install ollama"
        ) from exc

    def build(settings: ModelSettings) -> ProviderClient:
        return LlamaCppClient(
            LlamaCppConfig(
                model=settings.model,
                context_length=settings.context_length,
                max_output_tokens=settings.max_output_tokens,
                request_timeout=settings.request_timeout,
                temperature=settings.temperature,
                retry_max_attempts=settings.retry_max_attempts,
                retry_base_delay=settings.retry_base_delay,
            )
        )

    return build




_LOADERS: dict[str, Callable[[], ProviderFactory]] = {
    "ollama": _load_ollama,
    "llama.cpp": _load_llama_cpp
}


def available_providers() -> tuple[str, ...]:
    """Every provider name that can be selected, sorted."""

    return tuple(sorted(_LOADERS))


def create_provider(
    name: str,
    settings: ModelSettings,
) -> ProviderClient:
    """Build a provider client by name.

    Raises UnknownProviderError for an unregistered name, and
    ProviderNotAvailableError when the provider is registered
    but its package is not installed.
    """

    key = name.strip().lower()

    loader = _LOADERS.get(key)

    if loader is None:
        raise UnknownProviderError(
            f"Unknown provider {name!r}. Available: "
            + ", ".join(available_providers())
        )

    return loader()(settings)


__all__ = [
    "ModelSettings",
    "ProviderError",
    "ProviderFactory",
    "ProviderClient",
    "ProviderMessage",
    "ProviderNotAvailableError",
    "UnknownProviderError",
    "available_providers",
    "create_provider",
]
