from __future__ import annotations

from dataclasses import dataclass

from mcpeanut.config import DEFAULT_REQUEST_TIMEOUT


@dataclass(frozen=True, slots=True)
class OllamaConfig:
    """Configuration for an Ollama client."""

    model: str
    context_length: int
    max_output_tokens: int
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT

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
