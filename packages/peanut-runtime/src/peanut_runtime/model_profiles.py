"""Model profiles: describe a model and its hardware resource footprint.

A profile is static metadata used by the scheduler and resource manager to
decide whether a model fits within the configured budget and whether the
model must be pre-loaded or unloaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ModelProfile:
    """Static description of a local model.

    Attributes:
        name: Provider-neutral model identifier (e.g. ``llama.cpp:qwen``).
        description: Human-readable summary used in logs and UI.
        supported_formats: GGUF/GGUF-compatible formats accepted.
        context_length: Maximum context size supported by the model.
        max_output_tokens: Maximum output length.
        requires_gpu: Whether the model needs GPU offload.
        max_concurrent: Maximum number of simultaneous inference requests
            for this model (the scheduler may enforce a global lock).
        unloadable: Whether the model can be unloaded when idle.
    """

    name: str
    description: str
    supported_formats: tuple[str, ...]
    context_length: int
    max_output_tokens: int
    requires_gpu: bool = False
    max_concurrent: int = 1
    unloadable: bool = True


# Conservative initial set: one capable shared model, sequential roles.
MODEL_PROFILES: dict[str, ModelProfile] = {
    "qwen3.8": ModelProfile(
        name="qwen3.8",
        description="Qwen3.8 4B (Q5_K_M) — shared across all coding roles",
        supported_formats=("gguf",),
        context_length=8192,
        max_output_tokens=2048,
        requires_gpu=False,
        max_concurrent=1,
        unloadable=True,
    ),
}


def get_profile(name: str) -> Optional[ModelProfile]:
    """Return the profile for ``name``, or ``None`` if unknown.

    Names are normalized (lowercase, whitespace stripped) before lookup.
    """
    return MODEL_PROFILES.get(name.strip().lower())
