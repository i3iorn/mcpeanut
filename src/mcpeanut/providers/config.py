from __future__ import annotations

from dataclasses import dataclass

from mcpeanut.config import (
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_RETRY_MAX_ATTEMPTS,
    DEFAULT_RETRY_BASE_DELAY,
)


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Configuration for an Ollama client."""

    model: str
    context_length: int
    max_output_tokens: int
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT

    # None keeps Ollama's own sampling temperature (0.8); a value
    # in [0.0, 2.0] overrides it for every request.
    temperature: float | None = None

    retry_max_attempts: int = DEFAULT_RETRY_MAX_ATTEMPTS
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError(
                "model must not be empty."
            )

        if self.context_length <= 0:
            raise ValueError(
                "context_length must be greater than zero."
            )

        if self.max_output_tokens <= 0:
            raise ValueError(
                "max_output_tokens must be greater than zero."
            )

        if self.request_timeout <= 0:
            raise ValueError(
                "request_timeout must be greater than zero."
            )

        if self.temperature is not None and not (
            0.0 <= self.temperature <= 2.0
        ):
            raise ValueError(
                "temperature must be between 0.0 and 2.0, or None."
            )

        if self.retry_max_attempts < 1:
            raise ValueError(
                "retry_max_attempts must be at least 1."
            )

        if self.retry_base_delay < 0:
            raise ValueError(
                "retry_base_delay must not be negative."
            )
