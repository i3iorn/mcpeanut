from __future__ import annotations

import pytest

from mcpeanut.agent.messages import (
    NeutralToolCall,
    assistant_message,
    tool_result_message,
    user_message,
)
from mcpeanut.agent.providers.ollama_client.client import OllamaClient
from mcpeanut.agent.providers.ollama_client.message import OllamaMessage
from mcpeanut.agent.providers.ollama_client.tools import to_ollama_tools

from fakes import tool_def


class _Response:
    """Stands in for the ollama SDK's response object."""

    def __init__(self, message: dict) -> None:
        self.message = message


def test_from_response_mints_distinct_non_empty_ids():
    """Ollama sends no tool-call ids, so the adapter invents them.

    Without ids there is no way to say which result answers
    which call when a turn requests several tools.
    """

    response = _Response(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "search", "arguments": {"q": "a"}}},
                {"function": {"name": "lookup", "arguments": {"q": "b"}}},
            ],
        }
    )

    message = OllamaMessage.from_response(response)

    ids = [call.id for call in message.tool_calls]

    assert all(ids)
    assert len(set(ids)) == 2


def test_from_response_parses_json_string_arguments():
    """Some models emit the argument object as a JSON string."""

    response = _Response(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "search", "arguments": '{"q": "a"}'}},
            ],
        }
    )

    message = OllamaMessage.from_response(response)

    assert message.tool_calls[0].arguments == {"q": "a"}


def test_to_ollama_tools_shape():

    rendered = to_ollama_tools([tool_def("search", "Find things.")])

    assert rendered == [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Find things.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]


def test_to_ollama_messages_prepends_system_and_drops_ids():
    """Ollama wants a leading system message and has no id field."""

    call = NeutralToolCall(id="call_0_abc", name="search", arguments={"q": "a"})

    converted = OllamaClient._to_ollama_messages(
        [
            user_message("find things"),
            assistant_message("", (call,)),
            tool_result_message(
                "found",
                tool_call_id="call_0_abc",
                name="search",
            ),
        ],
        system="you are a robot",
    )

    assert converted[0] == {
        "role": "system",
        "content": "you are a robot",
    }

    assistant = converted[2]

    assert assistant["tool_calls"] == [
        {"function": {"name": "search", "arguments": {"q": "a"}}}
    ]

    # Neither the tool-call id nor the tool name survives: Ollama
    # has no field for either and correlates positionally.
    tool = converted[3]

    assert tool == {"role": "tool", "content": "found"}


def test_to_ollama_messages_rejects_an_unknown_role():

    with pytest.raises(ValueError, match="Invalid message role"):
        OllamaClient._to_ollama_messages([{"role": "wizard", "content": "hi"}])
