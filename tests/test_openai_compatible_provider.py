"""OpenAI-compatible local provider adapter tests."""

from __future__ import annotations

import json

import httpx
import pytest

from peanut_core.messages import (
    NeutralToolCall,
    assistant_message,
    tool_result_message,
    user_message,
)
from peanut_providers import ModelSettings, available_providers, create_provider
from peanut_providers.openai_compatible.client import OpenAICompatibleClient


def _mock_client(handler):
    transport = httpx.MockTransport(handler)
    return httpx.Client(transport=transport)


def test_openai_compatible_is_registered_and_needs_no_key():
    assert "openai-compatible" in available_providers()
    client = create_provider(
        "openai-compatible",
        ModelSettings(model="local-model", base_url="http://127.0.0.1:9999"),
    )
    assert client.provider_name == "openai-compatible"
    assert client.model == "local-model"


def test_openai_compatible_lists_models():
    seen = []

    def handler(request):
        seen.append((request.method, str(request.url)))
        return httpx.Response(
            200, json={"data": [{"id": "model-a"}, {"id": "model-b"}]}
        )

    client = OpenAICompatibleClient(
        ModelSettings(model="model-a", base_url="http://127.0.0.1:9999")
    )
    client._client = _mock_client(handler)

    assert client.models == ["model-a", "model-b"]
    assert seen == [
        ("GET", "http://127.0.0.1:9999/v1/models")
    ]


def test_openai_compatible_chat_sends_payload_and_parses_tool_calls():
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "thinking...",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "search",
                                        "arguments": '{"q": "hello"}',
                                    },
                                },
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "lookup",
                                        "arguments": "{}",
                                    },
                                },
                            ],
                        }
                    }
                ]
            },
        )

    client = OpenAICompatibleClient(
        ModelSettings(
            model="local-model",
            base_url="http://127.0.0.1:9999/v1",
            max_output_tokens=512,
            temperature=0.0,
        )
    )
    client._client = _mock_client(handler)

    call = NeutralToolCall(id="call_1", name="search", arguments={"q": "hi"})
    reply = client.chat(
        [
            user_message("find it"),
            assistant_message("", (call,)),
            tool_result_message("found", tool_call_id="call_1", name="search"),
        ],
        tools=(),
        system="be useful",
    )

    assert captured["url"] == "http://127.0.0.1:9999/v1/chat/completions"
    payload = captured["payload"]
    assert payload["model"] == "local-model"
    assert payload["max_tokens"] == 512
    assert payload["temperature"] == 0.0
    assert payload["messages"][0] == {
        "role": "system",
        "content": "be useful",
    }
    assert payload["messages"][2]["tool_calls"][0] == {
        "id": "call_1",
        "type": "function",
        "function": {
            "name": "search",
            "arguments": '{"q": "hi"}',
        },
    }
    assert payload["messages"][3]["tool_call_id"] == "call_1"
    assert payload["messages"][3]["name"] == "search"

    assert reply.content == "thinking..."
    assert len(reply.tool_calls) == 2
    assert reply.tool_calls[0].id == "call_1"
    assert reply.tool_calls[0].name == "search"
    assert reply.tool_calls[0].arguments == {"q": "hello"}
    assert reply.tool_calls[1].id  # minted when server omits the id
    assert reply.tool_calls[1].arguments == {}


def test_openai_compatible_renders_tool_schemas():
    captured = {}

    def handler(request):
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}}]},
        )

    from peanut_core.tools import ToolDefinition

    client = OpenAICompatibleClient(
        ModelSettings(model="m", base_url="http://127.0.0.1:9999")
    )
    client._client = _mock_client(handler)
    client.chat(
        [user_message("hi")],
        tools=(
            ToolDefinition(
                name="search",
                description="Find things.",
                input_schema={
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                },
            ),
        ),
    )

    assert captured["payload"]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Find things.",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                },
            },
        }
    ]


def test_model_settings_validates_base_url():
    with pytest.raises(ValueError, match="base_url"):
        ModelSettings(model="m", base_url="not-a-url")
