from __future__ import annotations

from dataclasses import dataclass

# Library defaults match the values mcpeanut ships in mcpeanut.yaml;
# applications pass their configured values explicitly.
_DEFAULT_CONTEXT_LENGTH = 32768
_DEFAULT_MAX_OUTPUT_TOKENS = 4096
_DEFAULT_REQUEST_TIMEOUT = 120.0
_DEFAULT_RETRY_MAX_ATTEMPTS = 3
_DEFAULT_RETRY_BASE_DELAY = 1.0


@dataclass(frozen=True, slots=True)
class ModelSettings:
    """The one configuration type across the provider seam.

    What every provider needs to know to answer one request,
    passed unchanged from the CLI through `create_provider` to
    the adapter's client constructor — there is no second,
    look-alike settings type for adapters to translate into.
    Those adapters that need provider-specific knobs grow this
    type; those that can't honor a field ignore it rather than
    fail.

    `context_length` is the one field a hosted provider may have
    no use for — it maps to Ollama's `num_ctx`, where the caller
    chooses the window, whereas hosted APIs fix it per model. An
    adapter that cannot honour it should ignore it rather than
    fail: callers set it from config for every role regardless of
    which provider ends up serving them.
    """

    model: str
    context_length: int = _DEFAULT_CONTEXT_LENGTH
    max_output_tokens: int = _DEFAULT_MAX_OUTPUT_TOKENS
    request_timeout: float = _DEFAULT_REQUEST_TIMEOUT

    # Endpoint URL for HTTP model providers (e.g. Ollama or an
    # OpenAI-compatible server). None lets the adapter use its default
    # local address; local llama.cpp ignores this field.
    base_url: str | None = None

    # Sampling temperature; None leaves the provider's default in
    # place. Adapters that expose temperature (Ollama does) map it
    # to their `options` block; others ignore it.
    temperature: float | None = None

    # Transient-failure retry policy for the *request* itself —
    # connection drops and 429/5xx overload responses, not
    # application-level failures. Only effective for adapters that
    # retry (the Ollama adapter does); others ignore these.
    retry_max_attempts: int = _DEFAULT_RETRY_MAX_ATTEMPTS
    retry_base_delay: float = _DEFAULT_RETRY_BASE_DELAY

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

        if self.base_url is not None:
            stripped = self.base_url.strip()
            if not stripped or not stripped.lower().startswith(
                ("http://", "https://")
            ):
                raise ValueError(
                    "base_url must be an http:// or https:// URL, or None."
                )
            object.__setattr__(self, "base_url", stripped.rstrip("/"))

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


__all__ = ["ModelSettings"]
