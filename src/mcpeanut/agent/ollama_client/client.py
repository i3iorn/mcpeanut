from __future__ import annotations

from typing import Any

import ollama

from .config import OllamaConfig
from .logging import ollama_logger
from .message import OllamaMessage
from .model import OllamaModel

_logger = ollama_logger


class OllamaClient:
    """Client responsible for all communication with Ollama."""

    def __init__(
        self,
        config: OllamaConfig,
    ) -> None:

        self.config = config

        # Dedicated client with timeout
        self._client = ollama.Client(
            timeout=config.request_timeout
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

        model_info = OllamaModel.load(self.config.model)

        _logger.debug(
            "Model metadata loaded.",
            extra={
                "event": "ollama_model_metadata_loaded",
                "model": self.config.model,
                "metadata_preview": str(model_info.to_dict())[:200],
            },
        )

        return model_info

    # --------------------------------------------------------
    # Chat
    # --------------------------------------------------------

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> OllamaMessage:
        """Send a chat request and return a normalized message."""

        _logger.debug(
            "Sending chat request to Ollama.",
            extra={
                "event": "ollama_chat_request",
                "model": self.config.model,
                "message_count": len(messages),
                "tool_schema_count": len(tools),
                "context_length": self.config.context_length,
                "max_output_tokens": self.config.max_output_tokens,
            },
        )

        try:
            response = self._client.chat(
                model=self.config.model,
                messages=messages,
                tools=tools,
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
                    "message_count": len(messages),
                    "tool_schema_count": len(tools),
                    "error": str(exc),
                },
            )

            raise RuntimeError(
                f"Ollama request failed: {exc}"
            ) from exc

        _logger.debug(
            "Ollama returned raw response.",
            extra={
                "event": "ollama_chat_response_received",
                "model": self.config.model,
                "response_preview": str(response)[:200],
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
                    "raw_response_preview": str(response)[:200],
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
                "tool_calls": [tc.name for tc in normalized.tool_calls],
            },
        )

        return normalized
