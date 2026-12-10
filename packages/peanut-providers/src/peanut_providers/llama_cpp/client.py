"""llama.cpp provider client: model loading and chat transport.

The tool-call text dialects llama-cpp-python's handlers cannot
parse live in ``dialects.py``; this module only moves messages
in and out of the loaded model. Mirrors the ollama subpackage
layout (client + message/dialect helpers).
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import llama_cpp
from llama_cpp.llama import Llama
from llama_cpp.llama_types import (
    ChatCompletion,
    ChatCompletionMessage,
)

from peanut_core.messages import (
    ASSISTANT_ROLE,
    ConversationMessage,
    NeutralToolCall,
    SYSTEM_ROLE,
    TOOL_ROLE,
    USER_ROLE,
    assistant_message,
)
from peanut_core.tools import ToolDefinition
from peanut_logging import get_logger

from ..errors import ProviderNotAvailableError
from ..protocols import ProviderClient, ProviderMessage
from ..settings import ModelSettings

from .dialects import _parse_tool_arguments, _recover_dialect_tool_calls


_logger = get_logger("llama_cpp")


@dataclass(frozen=True, slots=True)
class LlamaCppMessage:
    """Wraps a llama.cpp response into a ProviderMessage-compatible format."""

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


# Kept alive for the process lifetime: llama.cpp holds the raw
# function pointer, so letting the ctypes callback be collected
# would leave it calling into freed memory.
_LLAMA_LOG_CALLBACK: Any = None


def _suppress_llama_logs() -> None:
    """Silence llama.cpp's C++ stderr logging.

    ``Llama(verbose=False)`` only lowers llama-cpp-python's own
    Python logger; the kv-cache initialization notices
    (``llama_kv_cache_iswa: using full-size SWA cache``, V-cache
    padding) come from llama.cpp proper and print through its
    default log callback regardless. Installing a no-op callback
    once, before the first model load, quiets every load in the
    process. A build without ``llama_log_set`` keeps the noisy
    default rather than failing construction.
    """

    global _LLAMA_LOG_CALLBACK

    if _LLAMA_LOG_CALLBACK is not None:
        return

    try:
        callback_type = ctypes.CFUNCTYPE(
            None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p
        )
        _LLAMA_LOG_CALLBACK = callback_type(lambda *args: None)
        # The binding follows the C API: (callback, user_data).
        llama_cpp.llama_log_set(_LLAMA_LOG_CALLBACK, None)
    except Exception:
        _LLAMA_LOG_CALLBACK = None


class LlamaCppClient(ProviderClient):
    """Llama.cpp provider implementation."""

    provider_name = "llama.cpp"

    def __init__(self, config: ModelSettings) -> None:
        self._config = config

        model_value = config.model
        model_path = model_value

        if not os.path.isabs(model_value) and not os.path.exists(model_value):
            candidates = [
                model_value,
                os.path.join("models", model_value),
            ]
            for candidate in candidates:
                if os.path.isfile(candidate) and candidate.lower().endswith(".gguf"):
                    model_path = candidate
                    break

        _suppress_llama_logs()

        try:
            self._model = Llama(
                model_path=model_path,
                n_ctx=config.context_length,
                n_parts=-1,
                n_gpu_layers=0,
                seed=1337,
                f16_kv=True,
                logits_all=False,
                vocab_only=False,
                use_mmap=True,
                use_mlock=False,
                embedding=False,
                n_threads=None,
                n_batch=512,
                last_n_tokens_size=64,
                lora_base=None,
                lora_path=None,
                low_vram=False,
                tensor_split=None,
                rope_freq_base=10000.0,
                rope_freq_scale=1.0,
                n_gqa=None,
                rms_norm_eps=None,
                mul_mat_q=None,
                verbose=False,
                fa=True,
            )
        except ValueError as exc:
            raise ProviderNotAvailableError(
                f"Provider 'llama.cpp' cannot load model {model_path!r}: {exc}"
            ) from exc

        self._model_metadata = None
        self._effective_context_length: Optional[int] = None

    @property
    def model(self) -> str:
        return self._config.model

    @property
    def context_length(self) -> int:
        return self._config.context_length

    @property
    def max_output_tokens(self) -> int:
        return self._config.max_output_tokens

    @property
    def models(self) -> list[str]:
        return [self._config.model]

    @property
    def config(self) -> ModelSettings:
        return self._config

    def _get_effective_context_length(self) -> int:
        """Get the effective context length considering model limits."""
        if self._effective_context_length is not None:
            return self._effective_context_length

        requested = self.config.context_length
        self._effective_context_length = requested

        try:
            reported = self._model_metadata["n_ctx"] if self._model_metadata else None
        except Exception:
            reported = None

        if reported is None:
            return requested

        if requested > reported:
            self._effective_context_length = reported
            return reported

        return requested

    def _prepare_message(
        self, messages: Sequence[ConversationMessage]
    ) -> list[ChatCompletionMessage]:
        """Convert provider-neutral messages to llama.cpp format."""
        llama_messages: list[ChatCompletionMessage] = []
        for message in messages:
            role = message["role"]
            content = message["content"]

            if role not in (ASSISTANT_ROLE, USER_ROLE, SYSTEM_ROLE, TOOL_ROLE):
                raise ValueError(f"Invalid message role: {role}")

            tool_calls = message.get("tool_calls", ())
            if tool_calls:
                llama_messages.append({  # type: ignore[arg-type]
                    "role": role,
                    "content": content,
                    "tool_calls": [
                        self._prepare_tool_call(tc) for tc in tool_calls
                    ],
                })
            elif role == TOOL_ROLE:
                # Keep the attribution the neutral message carries:
                # which tool produced this output (and which call
                # it answers) is exactly what chat templates render
                # tool results by, and dropping it made every tool
                # result look alike to the model.
                entry: dict[str, Any] = {"role": role, "content": content}
                if message.get("name"):
                    entry["name"] = message["name"]
                if message.get("tool_call_id"):
                    entry["tool_call_id"] = message["tool_call_id"]
                llama_messages.append(entry)  # type: ignore[arg-type]
            else:
                llama_messages.append({  # type: ignore[typeddict-item]
                    "role": role,
                    "content": content,
                })

        return llama_messages

    def _prepare_tool_call(self, tool_call: NeutralToolCall) -> dict[str, Any]:
        """Convert NeutralToolCall to the shape the llama-cpp-python
        handlers read back when rendering an assistant tool-call
        turn into a prompt.

        `arguments` stays a mapping here, not a JSON string: the
        values are rendered through the model's jinja template,
        which expects to format the object itself (Nemotron's
        template raises ``tool_calls[].function.arguments must be
        a JSON object (mapping), not a string`` otherwise).
        """

        return {
            "id": tool_call.id,
            "type": "function",
            "function": {
                "name": tool_call.name,
                "arguments": dict(tool_call.arguments),
            },
        }

    def _to_provider_message(
        self,
        llama_message: ChatCompletion,
        known_tool_names: set[str] | None = None,
    ) -> LlamaCppMessage:
        """Convert llama.cpp response to provider-neutral LlamaCppMessage."""
        choice_msg = llama_message["choices"][0]["message"]
        content = choice_msg.get("content") or ""
        tool_calls: list[NeutralToolCall] = []

        raw_calls = choice_msg.get("tool_calls") or []
        for idx, tool_call in enumerate(raw_calls):
            func = tool_call.get("function") if isinstance(tool_call, dict) else None
            name = (func or tool_call).get("name", "")
            raw_args = (func or tool_call).get("arguments", {})
            tool_calls.append(
                NeutralToolCall(
                    id=tool_call.get("id") or f"call_{idx}",
                    name=name,
                    arguments=_parse_tool_arguments(raw_args),
                )
            )

        if not tool_calls and content.strip():
            recovered = _recover_dialect_tool_calls(content, known_tool_names)
            if recovered:
                _logger.debug(
                    "Recovered tool call from model text dialect.",
                    extra={
                        "event": "llama_tool_call_dialect_recovered",
                        "tools": [call.name for call in recovered],
                    },
                )
                return LlamaCppMessage(
                    role=ASSISTANT_ROLE,
                    content="",
                    tool_calls=recovered,
                )

        return LlamaCppMessage(
            role=ASSISTANT_ROLE,
            content=content,
            tool_calls=tuple(tool_calls),
        )

    def chat(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] | None = None,
        *,
        system: str | None = None,
    ) -> ProviderMessage:
        """Send a chat request to llama.cpp and return the model's reply."""
        llama_messages = self._prepare_message(messages)

        if system and system.strip():
            system_msg: ChatCompletionMessage = {
                "role": SYSTEM_ROLE,
                "content": system,
            }
            llama_messages = [system_msg] + llama_messages

        # Modern OpenAI-shaped `tools=`, not the legacy
        # `functions=` this used to pass: current llama-cpp-python
        # handlers are selected and driven off the tools payload,
        # and the legacy conversion is both deprecated and the
        # reason some templates rendered no tool schema at all.
        openai_tools: list[dict[str, Any]] | None = None
        if tools:
            openai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema
                        or {"type": "object", "properties": {}},
                    },
                }
                for tool in tools
            ]

        known_tool_names = (
            {tool.name for tool in tools} if tools else None
        )

        try:
            response = self._model.create_chat_completion(
                messages=llama_messages,
                tools=openai_tools,
                temperature=self.config.temperature
                if self.config.temperature is not None
                else 0.2,
                max_tokens=self.config.max_output_tokens,
            )
        except Exception as exc:
            raise RuntimeError(f"Llama.cpp chat failed: {exc}") from exc

        if response:
            return self._to_provider_message(response, known_tool_names)
        return LlamaCppMessage(role=ASSISTANT_ROLE, content="", tool_calls=())

    def abort_request(self) -> None:
        """Abort any in-flight chat request and reset for the next one."""
        pass
