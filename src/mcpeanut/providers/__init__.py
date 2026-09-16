from __future__ import annotations

import importlib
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
# Each entry is built by `_load_adapter`, which wraps a
# zero-argument loader whose SDK import happens on invocation,
# never at module scope. So `import mcpeanut` never drags in an
# SDK for a provider the user did not select, and a provider
# whose package is missing fails with a clear message at
# selection time instead of breaking the whole CLI at startup.
#
# The adapter callback is the adapter's client class itself: a
# class is already `Callable[[ModelSettings], ProviderClient]`,
# so no per-adapter translate-and-wrap closure is needed. The
# one configuration type across the seam is `ModelSettings` —
# adapters that need provider-specific knobs grow that type, and
# ignore the fields they can't honor (see its docstring).
#


class ProviderError(Exception):
    """Base class for provider selection and construction errors."""


class UnknownProviderError(ProviderError):
    """The requested provider name is not registered."""


class ProviderNotAvailableError(ProviderError):
    """The provider is registered but cannot be constructed:
    its SDK package is missing, or its adapter is a stub.
    """


ProviderFactory = Callable[[ModelSettings], ProviderClient]


def _load_adapter(
    provider: str,
    package: str,
    module: str,
    symbol: str,
) -> Callable[[], ProviderFactory]:
    """Build one entry of `_LOADERS` behind an import gate.

    A missing SDK package and a registered-but-stubbed adapter
    are different failure modes from an unknown provider name:
    both surface as ProviderNotAvailableError, each with a
    message that names its own cause rather than a copied one.
    """

    def loader() -> ProviderFactory:

        try:
            adapter = importlib.import_module(module)
            client = getattr(adapter, symbol)
        except ImportError as exc:
            raise ProviderNotAvailableError(
                f"Provider '{provider}' needs the '{package}' "
                f"package: pip install {package}"
            ) from exc
        except AttributeError as exc:
            raise ProviderNotAvailableError(
                f"Provider '{provider}' is registered but not "
                f"implemented yet (missing {module}.{symbol})."
            ) from exc

        return client

    return loader


_LOADERS: dict[str, Callable[[], ProviderFactory]] = {
    "ollama": _load_adapter(
        "ollama",
        "ollama",
        "mcpeanut.providers.ollama",
        "OllamaClient",
    ),
    "llama.cpp": _load_adapter(
        "llama.cpp",
        "llama-cpp-python",
        "mcpeanut.providers.llama_cpp",
        "LlamaCppClient",
    ),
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
