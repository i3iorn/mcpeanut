from __future__ import annotations

import os
from typing import Sequence, Any, Optional, Literal, Union
from dataclasses import dataclass

from llama_cpp.llama import Llama
from llama_cpp.llama_types import (
    ChatCompletionMessage,
    ChatCompletionFunction,
    ChatCompletionFunctionCall,
    ChatCompletion,
)

from mcpeanut.messages import (
    ConversationMessage,
    NeutralToolCall,
    ASSISTANT_ROLE,
    USER_ROLE,
    SYSTEM_ROLE,
    TOOL_ROLE,
    assistant_message,
    user_message,
)
from mcpeanut.providers.settings import ModelSettings
from mcpeanut.tools import ToolDefinition
from mcpeanut.providers.protocols import ProviderClient, ProviderMessage
from mcpeanut.providers import ProviderNotAvailableError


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


class LlamaCppClient(ProviderClient):
    """Llama.cpp provider implementation."""

    def __init__(self, config: ModelSettings) -> None:
        self._config = config

        # `model` is treated as a path to a GGUF model file, or a model name that
        # can be resolved to a path under the repository's models directory.
        model_value = config.model
        model_path = model_value

        if not os.path.isabs(model_value) and not os.path.exists(model_value):
            # Try common locations relative to the config value and cwd.
            candidates = [
                model_value,
                os.path.join("models", model_value),
                os.path.join("C:", os.path.sep, "Users", "micro", "models", model_value),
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
    ) -> Sequence[ChatCompletionMessage]:
        """Convert provider-neutral messages to llama.cpp format."""
        llama_messages: list[ChatCompletionMessage] = []
        for message in messages:
            role = message["role"]
            content = message["content"]

            if role not in (ASSISTANT_ROLE, USER_ROLE, SYSTEM_ROLE):
                raise ValueError(f"Invalid message role: {role}")

            llama_message: ChatCompletionMessage = {
                "role": role,
                "content": content,
            }

            # Handle tool calls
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
                llama_messages.append(llama_message)

        return llama_messages

    def _prepare_tool_call(self, tool_call: NeutralToolCall) -> ChatCompletionFunctionCall:
        """Convert NeutralToolCall to llama.cpp function call format."""
        return ChatCompletionFunctionCall(
            name=tool_call.name,
            arguments=tool_call.arguments,
        )

    def _to_conversation_message(
        self, llama_message: ChatCompletion
    ) -> ConversationMessage:
        """Convert llama.cpp response to provider-neutral format."""
        role = llama_message["choices"][0]["message"]["role"]
        content = llama_message["choices"][0]["message"]["content"]
        tool_calls = []

        # Extract tool calls if present
        if (
            "message" in llama_message["choices"][0]
            and "tool_calls" in llama_message["choices"][0]["message"]
        ):
            for tool_call in llama_message["choices"][0]["message"]["tool_calls"]:
                tool_calls.append(
                    NeutralToolCall(
                        id=tool_call["id"],
                        name=tool_call["name"],
                        arguments=tool_call["arguments"],
                    )
                )

        return assistant_message(
            content=content,
            tool_calls=tuple(tool_calls) if tool_calls else (),
        )

    def chat(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] | None = None,
        *,
        system: str | None = None,
    ) -> ProviderMessage:
        """Send a chat request to llama.cpp and return the model's reply."""
        # Convert provider-neutral messages to llama.cpp format
        llama_messages = self._prepare_message(messages)

        # Handle system message if provided
        if system:
            system_message = user_message(f"### System: {system}")
            llama_messages = [system_message] + list(llama_messages[1:])

        # Convert tool definitions to llama.cpp format
        functions: list[ChatCompletionFunction] = []
        if tools:
            for tool in tools:
                functions.append(
                    ChatCompletionFunction(
                        name=tool.name,
                        description=tool.description,
                        parameters={"type": "object", "properties": tool.input_schema},
                    )
                )

        # Call llama.cpp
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

        # Convert response to provider-neutral format
        if response:
            return self._to_conversation_message(response)
        else:
            # Empty response - return empty message
            return assistant_message(
                content="",
                tool_calls=(),
            )

    def abort_request(self) -> None:
        """Abort any in-flight chat request and reset for the next one."""
        # Llama.cpp doesn't have a built-in abort mechanism
        # The model object is stateless, so we just need to ensure we're ready
        # for the next request. This is a no-op for llama.cpp.
        pass
