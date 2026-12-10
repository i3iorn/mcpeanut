"""Provider selection/construction errors.

Kept out of the package root so adapters can import them without
importing the registry that lazily loads the adapters themselves
(the llama.cpp adapter importing ``peanut_providers`` root worked
only because adapter loading is deferred; depending on that
accident is a cycle waiting for a refactor to trigger). The root
re-exports these names for existing callers.
"""

from __future__ import annotations


class ProviderError(Exception):
    """Base class for provider selection and construction errors."""


class UnknownProviderError(ProviderError):
    """The requested provider name is not registered."""


class ProviderNotAvailableError(ProviderError):
    """The provider is registered but cannot be constructed:
    its SDK package is missing, or its adapter is a stub.
    """
