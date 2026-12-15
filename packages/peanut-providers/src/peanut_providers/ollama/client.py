from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import ollama

from ..settings import ModelSettings
from .logging import ollama_logger
from .message import OllamaMessage
from .model import OllamaModel
from .retry import retry
from .tool_call import render_tool_call
from .tools import to_ollama_tools
from peanut_core.messages import (
    ASSISTANT_ROLE,
    SYSTEM_ROLE,
    TOOL_ROLE,
    USER_ROLE,
    ConversationMessage,
)
from peanut_core.tools import ToolDefinition

_logger = ollama_logger

_VALID_ROLES = {
    SYSTEM_ROLE,
    USER_ROLE,
    ASSISTANT_ROLE,
    TOOL_ROLE,
}


class OllamaClient:
    """Client responsible for communication with Ollama."""

    provider_name = "ollama"

    def __init__(self, config: ModelSettings) -> None:
        self.config = config

        # Resolved lazily on first request (see get_model_info /
        # _clamp_context_length); None until then.
        self._model_metadata: OllamaModel | None = None
        self._effective_context_length: int | None = None

        self._client = self._build_client(
            timeout=config.request_timeout,
            host=config.base_url,
        )

        _logger.debug(
            "OllamaClient initialized.",
            extra={
                "event": "ollama_client_initialized",
                "model": config.model,
                "context_length": config.context_length,
                "max_output_tokens": config.max_output_tokens,
                "request_timeout": config.request_timeout,
                "temperature": config.temperature,
            },
        )

    @staticmethod
    def _build_client(*, timeout: float, host: str | None):
        if host:
            return ollama.Client(host=host, timeout=timeout)
        return ollama.Client(timeout=timeout)

    # --------------------------------------------------------
    # Properties
    # --------------------------------------------------------

    @property
    def model(self) -> str:
        return self.config.model

    @property
    def context_length(self) -> int:
        return self.config.context_length

    @property
    def max_output_tokens(self) -> int:
        return self.config.max_output_tokens

    # --------------------------------------------------------
    # Model metadata
    # --------------------------------------------------------

    def get_model_info(self) -> OllamaModel:
        """Load metadata for the configured model, cached."""

        if self._model_metadata is not None:
            return self._model_metadata

        _logger.debug(
            "Loading model metadata.",
            extra={
                "event": "ollama_model_metadata_request",
                "model": self.config.model,
            },
        )

        try:
            model_info = retry(
                lambda: OllamaModel.load(
                    self.config.model, host=self.config.base_url
                ),
                max_attempts=self.config.retry_max_attempts,
                base_delay=self.config.retry_base_delay,
                description="loading model metadata",
            )

        except Exception as exc:
            _logger.exception(
                "Failed to load model metadata.",
                extra={
                    "event": "ollama_model_metadata_failed",
                    "model": self.config.model,
                    "error": str(exc),
                },
            )

            raise RuntimeError(
                f"Failed to load Ollama model metadata: {exc}"
            ) from exc

        self._model_metadata = model_info

        _logger.debug(
            "Ollama model metadata loaded.",
            extra={
                "event": "ollama_model_metadata_loaded",
                "model": self.config.model,
                "context_length": model_info.context_length,
                "parameter_size": model_info.parameter_size,
                "quantization": model_info.quantization,
            },
        )

        return model_info

    def _effective_context(self) -> int:
        """
        The window to actually request via num_ctx.

        Clamped to the model's own advertised context when that is
        knowable and smaller than the configured window. Asking a
        small local model for a 32K window it can't honor wastes
        — and on low-memory machines fails — for nothing; Ollama
        silently caps what it allocates, and a too-large request
        can squander KV cache memory. Metadata failures fall back
        to the configured value, so a momentarily-unreachable
        Ollama never blocks a chat that doesn't strictly need the
        clamp.
        """

        if self._effective_context_length is not None:
            return self._effective_context_length

        requested = self.config.context_length
        self._effective_context_length = requested

        try:
            reported = self.get_model_info().context_length
        except Exception as exc:
            _logger.warning(
                "Could not read model context length (%s); using "
                "the configured value %d.",
                exc,
                requested,
            )
            return requested

        if reported is None:
            return requested

        if requested > reported:
            _logger.warning(
                "Clamping num_ctx %d -> %d for model '%s' to match "
                "its advertised context length.",
                requested,
                reported,
                self.config.model,
            )
            self._effective_context_length = reported

        return self._effective_context_length

    # --------------------------------------------------------
    # Chat
    # --------------------------------------------------------

    def chat(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] | None = None,
        *,
        system: str | None = None,
    ) -> OllamaMessage:
        """
        Send a chat request to Ollama.

        `messages` are provider-neutral conversation messages and
        `tools` are neutral tool definitions; converting both to
        Ollama's wire format happens inside this client.

        `system` arrives out of band and is prepended as a system
        message, which is where Ollama expects it.
        """

        normalized_tools = to_ollama_tools(tools or ())
        ollama_messages = self._to_ollama_messages(messages, system=system)

        num_ctx = self._effective_context()

        _logger.debug(
            "Sending chat request to Ollama.",
            extra={
                "event": "ollama_chat_request",
                "model": self.config.model,
                "message_count": len(ollama_messages),
                "tool_schema_count": len(normalized_tools),
                "context_length": num_ctx,
                "max_output_tokens": self.config.max_output_tokens,
                "temperature": self.config.temperature,
            },
        )

        def send() -> Any:
            options: dict[str, Any] = {
                "num_ctx": num_ctx,
                "num_predict": self.config.max_output_tokens,
            }

            if self.config.temperature is not None:
                options["temperature"] = self.config.temperature

            return self._client.chat(
                model=self.config.model,
                messages=ollama_messages,
                tools=normalized_tools,
                options=options,
            )

        try:
            response = retry(
                send,
                max_attempts=self.config.retry_max_attempts,
                base_delay=self.config.retry_base_delay,
                description="chat request",
            )

        except Exception as exc:
            _logger.exception(
                "Ollama chat request failed.",
                extra={
                    "event": "ollama_chat_exception",
                    "model": self.config.model,
                    "message_count": len(ollama_messages),
                    "tool_schema_count": len(normalized_tools),
                    "error": str(exc),
                },
            )

            raise RuntimeError(
                f"Ollama request failed: {exc}"
            ) from exc

        _logger.debug(
            "Ollama chat response received.",
            extra={
                "event": "ollama_chat_response_received",
                "model": self.config.model,
            },
        )

        try:
            normalized = OllamaMessage.from_response(response)

        except Exception as exc:
            _logger.exception(
                "Failed to parse Ollama response.",
                extra={
                    "event": "ollama_response_parse_failed",
                    "model": self.config.model,
                    "error": str(exc),
                },
            )

            raise RuntimeError(
                f"Failed to parse Ollama response: {exc}"
            ) from exc

        _logger.debug(
            "Ollama response normalized.",
            extra={
                "event": "ollama_response_normalized",
                "model": self.config.model,
                "has_tool_calls": normalized.has_tool_calls,
                "content_length": len(normalized.content),
                "tool_call_count": len(normalized.tool_calls),
            },
        )

        return normalized

    def abort_request(self) -> None:
        """Abort any in-flight chat request and reset for the next one.

        The ollama SDK wraps a single httpx session that is reused for
        every call; closing it tears down any request currently
        blocked on the network, which is how a cooperative stop
        becomes a *fast* stop when a model call is slow. The session
        is then rebuilt so the next request works normally.

        Called from the key-watcher thread while chat() is on the
        main thread — safe because exactly this method owns the
        session, and the running call fails with a descriptive
        transport error that retry() sees as transient and gives up
        on quickly after a stop.
        """

        httpx_client = getattr(self._client, "_client", None)

        if httpx_client is None:
            return

        try:
            is_closed = getattr(httpx_client, "is_closed", False)

            if is_closed is True:
                return

            close = getattr(httpx_client, "close", None)

            if close is not None:
                close()

        except Exception as exc:
            _logger.warning(
                "Failed to abort the in-flight Ollama request; "
                "the stop will still land at the next checkpoint.",
                extra={
                    "event": "ollama_abort_failed",
                    "error": str(exc),
                },
            )
            return

        # Rebuild the session so the next request works normally; the
        # closed httpx client is not reusable.
        self._client = self._build_client(
            timeout=self.config.request_timeout,
            host=self.config.base_url,
        )

        _logger.debug(
            "Aborted the in-flight Ollama request; session rebuilt.",
            extra={"event": "ollama_abort_complete"},
        )

    # --------------------------------------------------------
    # Message conversion
    # --------------------------------------------------------

    @staticmethod
    def _to_ollama_messages(
        messages: Sequence[ConversationMessage],
        *,
        system: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Convert provider-neutral messages into Ollama message dictionaries.

        The conversion is intentionally kept here rather than in
        Conversation, keeping Conversation independent of Ollama.

        Two neutral concepts have no Ollama equivalent and are
        dropped on the way down: tool-call ids (Ollama correlates
        results positionally) and the `name` on a tool result.
        """

        converted: list[dict[str, Any]] = []

        if system and system.strip():
            converted.append(
                {
                    "role": SYSTEM_ROLE,
                    "content": system,
                }
            )

        for index, message in enumerate(messages):
            role = message.get("role")
            content = message.get("content")

            if role not in _VALID_ROLES:
                raise ValueError(
                    f"Invalid message role at index {index}: {role!r}"
                )

            if not isinstance(content, str):
                raise TypeError(
                    f"Message content at index {index} must be a string."
                )

            entry: dict[str, Any] = {
                "role": role,
                "content": content,
            }

            tool_calls = message.get("tool_calls")

            if tool_calls:
                entry["tool_calls"] = [
                    render_tool_call(call) for call in tool_calls
                ]

            converted.append(entry)

        return converted

    @property
    def models(self) -> list[str]:
        """Names of the models installed on the local Ollama server.

        ``ollama.Client().list()`` returns a ``ListResponse`` whose
        ``models`` attribute holds one ``Model`` per installed model;
        iterating the response itself yields pydantic ``(key, value)``
        pairs, not models. Older SDKs/mock objects may instead return
        a bare list or a ``{"models": [...]}`` dict, and entries may be
        objects or dicts exposing the name as ``model`` or ``name`` —
        all of those shapes are unwrapped here.
        """

        response = self._client.list()

        if isinstance(response, dict):
            entries = response.get("models") or []
        else:
            entries = getattr(response, "models", response) or []

        names: list[str] = []
        for entry in entries:
            if isinstance(entry, dict):
                name = entry.get("model") or entry.get("name")
            else:
                name = getattr(entry, "model", None) or getattr(
                    entry, "name", None
                )
            if name:
                names.append(str(name))

        return names
