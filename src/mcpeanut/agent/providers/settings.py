from __future__ import annotations

from dataclasses import dataclass

from mcpeanut.config import DEFAULT_REQUEST_TIMEOUT


@dataclass(frozen=True, slots=True)
class ModelSettings:
    """What every provider needs to know to answer one request.

    Adapters translate these into their own configuration
    object; nothing here names a provider.

    `context_length` is the one field a hosted provider may have
    no use for — it maps to Ollama's `num_ctx`, where the caller
    chooses the window, whereas hosted APIs fix it per model. An
    adapter that cannot honour it should ignore it rather than
    fail: callers set it from config for every role regardless of
    which provider ends up serving them.
    """

    model: str
    context_length: int
    max_output_tokens: int
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT

    def __post_init__(self) -> None:

        if not self.model.strip():
            raise ValueError("model must not be empty.")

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


__all__ = ["ModelSettings"]
