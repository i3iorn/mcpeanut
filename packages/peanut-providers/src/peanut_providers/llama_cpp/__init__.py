from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from llama_cpp.llama import Llama
from llama_cpp.llama_types import (
    ChatCompletion,
    ChatCompletionFunction,
    ChatCompletionFunctionCall,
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
from peanut_providers import ProviderNotAvailableError
from peanut_providers.protocols import ProviderClient, ProviderMessage
from peanut_providers.settings import ModelSettings
from peanut_core.tools import ToolDefinition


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


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return {}


class LlamaCppClient(ProviderClient):
    """Llama.cpp provider implementation."""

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
            else:
                llama_messages.append({  # type: ignore[typeddict-item]
                    "role": role,
                    "content": content,
                })

        return llama_messages

    def _prepare_tool_call(self, tool_call: NeutralToolCall) -> ChatCompletionFunctionCall:
        """Convert NeutralToolCall to llama.cpp function call format."""
        return ChatCompletionFunctionCall(
            name=tool_call.name,
            arguments=json.dumps(tool_call.arguments),
        )

    def _to_provider_message(
        self, llama_message: ChatCompletion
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

        functions: list[ChatCompletionFunction] = []
        if tools:
            for tool in tools:
                functions.append(
                    ChatCompletionFunction(
                        name=tool.name,
                        description=tool.description,
                        parameters=tool.input_schema or {"type": "object", "properties": {}},
                    )
                )

        try:
            response = self._model.create_chat_completion(
                messages=llama_messages,
                functions=functions if tools else None,
                temperature=self.config.temperature
                if self.config.temperature is not None
                else 0.2,
                max_tokens=self.config.max_output_tokens,
            )
        except Exception as exc:
            raise RuntimeError(f"Llama.cpp chat failed: {exc}") from exc

        if response:
            return self._to_provider_message(response)
        return LlamaCppMessage(role=ASSISTANT_ROLE, content="", tool_calls=())

    def abort_request(self) -> None:
        """Abort any in-flight chat request and reset for the next one."""
        pass
