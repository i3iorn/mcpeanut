"""OpenAI-compatible local-server provider.

Talks to local model servers that expose the OpenAI chat-completions
API (llama.cpp server, LM Studio, vLLM, text-generation-webui, local
gateways, etc.). The endpoint is supplied through
``ModelSettings.base_url``; no hosted API key is required by default.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from peanut_core.messages import (
    ASSISTANT_ROLE,
    SYSTEM_ROLE,
    TOOL_ROLE,
    USER_ROLE,
    ConversationMessage,
    NeutralToolCall,
    assistant_message,
)
from peanut_core.tools import ToolDefinition
from peanut_logging import get_logger

from ..settings import ModelSettings

_logger = get_logger("openai_compatible")

DEFAULT_OPENAI_COMPATIBLE_BASE_URL = "http://127.0.0.1:8080"

_VALID_ROLES = {
    SYSTEM_ROLE,
    USER_ROLE,
    ASSISTANT_ROLE,
    TOOL_ROLE,
}


@dataclass(frozen=True, slots=True)
class OpenAICompatibleMessage:
    """One assistant reply parsed from an OpenAI-compatible server."""

    role: str
    content: str
    tool_calls: tuple[NeutralToolCall, ...] = ()

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    @property
    def is_empty(self) -> bool:
        return not (self.content.strip() or self.tool_calls)

    def to_conversation_message(self) -> ConversationMessage:
        return assistant_message(
            content=self.content,
            tool_calls=self.tool_calls,
        )


def _api_base_url(base_url: str) -> str:
    """Return an API base ending in ``/v1``."""

    stripped = base_url.strip().rstrip("/")
    if stripped.endswith("/v1"):
        return stripped
    return f"{stripped}/v1"


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(
                part.get("text"), str
            ):
                parts.append(part["text"])
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


class OpenAICompatibleClient:
    """Provider client for local OpenAI-compatible HTTP servers."""

    provider_name = "openai-compatible"

    def __init__(self, config: ModelSettings) -> None:
        base_url = (
            config.base_url or DEFAULT_OPENAI_COMPATIBLE_BASE_URL
        )
        self._config = config
        self._base_url = base_url.rstrip("/")
        self._api_url = _api_base_url(self._base_url)
        self._client = httpx.Client(timeout=config.request_timeout)
        _logger.debug(
            "OpenAICompatibleClient initialized.",
            extra={
                "event": "openai_compatible_initialized",
                "base_url": self._base_url,
                "model": config.model,
                "context_length": config.context_length,
                "max_output_tokens": config.max_output_tokens,
            },
        )

    @property
    def config(self) -> ModelSettings:
        return self._config

    @property
    def model(self) -> str:
        return self._config.model

    @property
    def models(self) -> list[str]:
        """Model ids reported by the server's ``/v1/models`` endpoint."""

        data = self._request_json("GET", "/models")
        raw_models: Any = []
        if isinstance(data, dict):
            raw_models = data.get("data")
            if raw_models is None:
                raw_models = data.get("models", [])
        elif isinstance(data, list):
            raw_models = data

        names: list[str] = []
        if isinstance(raw_models, list):
            for entry in raw_models:
                if isinstance(entry, str):
                    names.append(entry)
                elif isinstance(entry, dict):
                    name = entry.get("id") or entry.get("name")
                    if isinstance(name, str) and name.strip():
                        names.append(name.strip())
        return names

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self._api_url}{path}"
        attempts = max(1, self._config.retry_max_attempts)
        last_error: Exception | None = None

        for attempt in range(attempts):
            try:
                response = self._client.request(
                    method, url, json=payload
                )
                status = response.status_code
                if status == 429 or status >= 500:
                    raise httpx.HTTPStatusError(
                        f"HTTP {status}",
                        request=response.request,
                        response=response,
                    )
                if status >= 400:
                    detail = response.text[:500]
                    raise RuntimeError(
                        f"OpenAI-compatible request failed "
                        f"(HTTP {status}): {detail}"
                    )
                return response.json()
            except RuntimeError:
                raise
            except (
                httpx.TransportError,
                httpx.TimeoutException,
                httpx.HTTPStatusError,
            ) as exc:
                last_error = exc
                if attempt + 1 >= attempts:
                    break
                time.sleep(
                    self._config.retry_base_delay * (2 ** attempt)
                )

        raise RuntimeError(
            f"OpenAI-compatible request failed: {last_error}"
        ) from last_error

    def abort_request(self) -> None:
        """Close the in-flight HTTP session and rebuild it."""

        try:
            self._client.close()
        except Exception:
            _logger.debug(
                "Ignoring error while aborting HTTP client.",
                exc_info=True,
            )
        self._client = httpx.Client(
            timeout=self._config.request_timeout
        )

    def _to_openai_messages(
        self,
        messages: Sequence[ConversationMessage],
        *,
        system: str | None = None,
    ) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        if system and system.strip():
            converted.append(
                {"role": SYSTEM_ROLE, "content": system}
            )

        for index, message in enumerate(messages):
            role = message.get("role")
            content = message.get("content", "")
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
            if role == ASSISTANT_ROLE:
                tool_calls = message.get("tool_calls") or ()
                if tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(
                                    call.arguments,
                                    ensure_ascii=False,
                                ),
                            },
                        }
                        for call in tool_calls
                    ]
            elif role == TOOL_ROLE:
                tool_call_id = message.get("tool_call_id")
                if tool_call_id:
                    entry["tool_call_id"] = tool_call_id
                name = message.get("name")
                if name:
                    entry["name"] = name
            converted.append(entry)

        return converted

    @staticmethod
    def _to_openai_tools(
        tools: Sequence[ToolDefinition],
    ) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in tools
        ]

    def chat(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] | None = None,
        *,
        system: str | None = None,
    ) -> OpenAICompatibleMessage:
        converted_messages = self._to_openai_messages(
            messages, system=system
        )
        rendered_tools = self._to_openai_tools(tools or ())

        payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": converted_messages,
            "max_tokens": self._config.max_output_tokens,
        }
        if rendered_tools:
            payload["tools"] = rendered_tools
            payload["tool_choice"] = "auto"
        if self._config.temperature is not None:
            payload["temperature"] = self._config.temperature

        data = self._request_json(
            "POST", "/chat/completions", payload=payload
        )

        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices:
            error = data.get("error") if isinstance(data, dict) else data
            raise RuntimeError(
                f"OpenAI-compatible response contained no choices: {error}"
            )

        message = choices[0].get("message") or {}
        content = _message_text(message.get("content"))
        calls: list[NeutralToolCall] = []
        for index, raw_call in enumerate(
            message.get("tool_calls") or []
        ):
            if not isinstance(raw_call, dict):
                continue
            function = raw_call.get("function") or {}
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            call_id = raw_call.get("id")
            if not isinstance(call_id, str) or not call_id.strip():
                call_id = f"call_{index}_{uuid.uuid4().hex[:8]}"
            calls.append(
                NeutralToolCall(
                    id=call_id,
                    name=name.strip(),
                    arguments=_parse_arguments(
                        function.get("arguments")
                    ),
                )
            )

        return OpenAICompatibleMessage(
            role="assistant",
            content=content,
            tool_calls=tuple(calls),
        )
