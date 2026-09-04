from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import ollama

from .config import OllamaConfig
from .logging import ollama_logger
from .message import OllamaMessage
from .model import OllamaModel
from .tool_call import render_tool_call
from .tools import to_ollama_tools
from ...config import SYSTEM_ROLE, USER_ROLE, ASSISTANT_ROLE, TOOL_ROLE
from ...messages import ConversationMessage
from ...tools import ToolDefinition

_logger = ollama_logger

_VALID_ROLES = {
    SYSTEM_ROLE,
    USER_ROLE,
    ASSISTANT_ROLE,
    TOOL_ROLE,
}


class OllamaClient:
    """Client responsible for communication with Ollama."""

    def __init__(self, config: OllamaConfig) -> None:
        self.config = config

        self._client = ollama.Client(
            timeout=config.request_timeout,
        )

        _logger.debug(
            "OllamaClient initialized.",
            extra={
                "event": "ollama_client_initialized",
                "model": config.model,
                "context_length": config.context_length,
                "max_output_tokens": config.max_output_tokens,
                "request_timeout": config.request_timeout,
            },
        )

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
        """Load metadata for the configured model."""

        _logger.debug(
            "Loading model metadata.",
            extra={
                "event": "ollama_model_metadata_request",
                "model": self.config.model,
            },
        )

        try:
            model_info = OllamaModel.load(self.config.model)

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

        _logger.debug(
            "Ollama model metadata loaded.",
            extra={
                "event": "ollama_model_metadata_loaded",
                "model": self.config.model,
            },
        )

        return model_info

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

        _logger.debug(
            "Sending chat request to Ollama.",
            extra={
                "event": "ollama_chat_request",
                "model": self.config.model,
                "message_count": len(ollama_messages),
                "tool_schema_count": len(normalized_tools),
                "context_length": self.config.context_length,
                "max_output_tokens": self.config.max_output_tokens,
            },
        )

        try:
            response = self._client.chat(
                model=self.config.model,
                messages=ollama_messages,
                tools=normalized_tools,
                options={
                    "num_ctx": self.config.context_length,
                    "num_predict": self.config.max_output_tokens,
                },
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
