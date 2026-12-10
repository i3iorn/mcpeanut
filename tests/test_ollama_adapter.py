from __future__ import annotations

import ollama
import pytest

from peanut_core.messages import (
    NeutralToolCall,
    assistant_message,
    tool_result_message,
    user_message,
)
from peanut_providers.ollama.client import OllamaClient
from peanut_providers import ModelSettings
from peanut_providers.ollama.message import OllamaMessage
from peanut_providers.ollama.retry import is_transient_failure
from peanut_providers.ollama.tools import to_ollama_tools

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


def _ok_response(text: str = "hi") -> _Response:
    return _Response({"role": "assistant", "content": text})


# ----------------------------------------------------------------------
# Retry with backoff on transient Ollama failures
# ----------------------------------------------------------------------


def test_is_transient_failure_classifies_errors():
    """429/5xx and connection/timeout errors are retriable; a 404 is not."""

    assert is_transient_failure(ConnectionError("reset"))
    assert is_transient_failure(TimeoutError("timed out"))
    assert is_transient_failure(
        ollama.ResponseError("busy", status_code=429)
    )
    assert is_transient_failure(
        ollama.ResponseError("upstream down", status_code=503)
    )
    assert not is_transient_failure(
        ollama.ResponseError("model not found", status_code=404)
    )
    assert not is_transient_failure(ValueError("bad input"))

    # Adapters that wrap a transient SDK error (RuntimeError over a
    # timeout, e.g.) must still be classified as retriable.
    wrapped = RuntimeError("metadata load failed")
    wrapped.__cause__ = TimeoutError("connection to Ollama timed out")
    assert is_transient_failure(wrapped)


def _stub_show(monkeypatch) -> None:
    """Keep model-metadata lookup off the network in chat tests."""

    monkeypatch.setattr(
        "peanut_providers.ollama.client.ollama.show",
        lambda name: {},
    )


def test_chat_retries_transient_failures_then_succeeds(monkeypatch):
    _stub_show(monkeypatch)

    client = OllamaClient(
        ModelSettings(
            model="test-model",
            context_length=4096,
            max_output_tokens=512,
            retry_max_attempts=4,
            retry_base_delay=0.01,
        )
    )

    attempts = []

    def flaky_chat(*args, **kwargs):
        attempts.append((args, kwargs))
        if len(attempts) < 3:
            raise ollama.ResponseError("overloaded", status_code=429)
        return _ok_response("finally")

    monkeypatch.setattr(client._client, "chat", flaky_chat)
    monkeypatch.setattr(
        "peanut_providers.ollama.retry.time.sleep",
        lambda _s: None,
    )

    message = client.chat([user_message("hi")])

    assert message.content == "finally"
    assert len(attempts) == 3


def test_chat_does_not_retry_an_application_error(monkeypatch):
    _stub_show(monkeypatch)

    client = OllamaClient(
        ModelSettings(
            model="test-model",
            context_length=4096,
            max_output_tokens=512,
            retry_max_attempts=4,
            retry_base_delay=0.01,
        )
    )

    attempts = []

    def failing_chat(*args, **kwargs):
        attempts.append(1)
        raise ollama.ResponseError("model not found", status_code=404)

    monkeypatch.setattr(client._client, "chat", failing_chat)
    monkeypatch.setattr(
        "peanut_providers.ollama.retry.time.sleep",
        lambda _s: None,
    )

    with pytest.raises(RuntimeError, match="model not found"):
        client.chat([user_message("hi")])

    assert len(attempts) == 1


def test_retry_exhaustion_raises_the_last_error(monkeypatch):
    _stub_show(monkeypatch)

    client = OllamaClient(
        ModelSettings(
            model="test-model",
            context_length=4096,
            max_output_tokens=512,
            retry_max_attempts=2,
            retry_base_delay=0.01,
        )
    )

    attempts = []

    def always_busy(*args, **kwargs):
        attempts.append(1)
        raise ollama.ResponseError("busy", status_code=429)

    monkeypatch.setattr(client._client, "chat", always_busy)
    monkeypatch.setattr(
        "peanut_providers.ollama.retry.time.sleep",
        lambda _s: None,
    )

    with pytest.raises(RuntimeError, match="busy"):
        client.chat([user_message("hi")])

    assert len(attempts) == 2


# ----------------------------------------------------------------------
# num_ctx clamped to the model's advertised context
# ----------------------------------------------------------------------


def test_num_ctx_is_clamped_to_the_models_context_length(monkeypatch):
    """Configured 32768 with a model advertising 8192 → ask for 8192."""

    client = OllamaClient(
        ModelSettings(
            model="small-model",
            context_length=32768,
            max_output_tokens=512,
        )
    )

    def fake_show(name):
        return {
            "model_info": {"llama.context_length": 8192},
            "details": {
                "parameter_size": "3B",
                "quantization_level": "Q4_K_M",
            },
        }

    monkeypatch.setattr(
        "peanut_providers.ollama.client.ollama.show",
        fake_show,
    )

    seen: dict[str, object] = {}

    def capture_chat(*args, **kwargs):
        seen["options"] = kwargs["options"]
        return _ok_response()

    monkeypatch.setattr(client._client, "chat", capture_chat)

    client.chat([user_message("hi")])

    assert seen["options"]["num_ctx"] == 8192


def test_num_ctx_keeps_configured_value_when_metadata_hides_it(monkeypatch):
    """Metadata failure must fall back to the configured window, not fail."""

    client = OllamaClient(
        ModelSettings(
            model="tiny-model",
            context_length=4096,
            max_output_tokens=512,
        )
    )

    def fake_show(name):
        return {}

    monkeypatch.setattr(
        "peanut_providers.ollama.client.ollama.show",
        fake_show,
    )

    seen: dict[str, object] = {}

    def capture_chat(*args, **kwargs):
        seen["options"] = kwargs["options"]
        return _ok_response()

    monkeypatch.setattr(client._client, "chat", capture_chat)

    client.chat([user_message("hi")])

    assert seen["options"]["num_ctx"] == 4096


# ----------------------------------------------------------------------
# Temperature
# ----------------------------------------------------------------------


def test_temperature_is_sent_when_configured(monkeypatch):
    _stub_show(monkeypatch)
    client = OllamaClient(
        ModelSettings(
            model="test-model",
            context_length=4096,
            max_output_tokens=512,
            temperature=0.2,
        )
    )

    seen: dict[str, object] = {}

    def capture_chat(*args, **kwargs):
        seen["options"] = kwargs["options"]
        return _ok_response()

    monkeypatch.setattr(client._client, "chat", capture_chat)

    client.chat([user_message("hi")])

    assert seen["options"]["temperature"] == 0.2


def test_temperature_is_omitted_when_not_configured(monkeypatch):
    _stub_show(monkeypatch)
    client = OllamaClient(
        ModelSettings(
            model="test-model",
            context_length=4096,
            max_output_tokens=512,
            temperature=None,
        )
    )

    seen: dict[str, object] = {}

    def capture_chat(*args, **kwargs):
        seen["options"] = kwargs["options"]
        return _ok_response()

    monkeypatch.setattr(client._client, "chat", capture_chat)

    client.chat([user_message("hi")])

    assert "temperature" not in seen["options"]


def _client_with_list_response(response) -> OllamaClient:
    """An OllamaClient whose ``list()`` returns ``response`` — the
    constructor itself does not talk to the server."""

    from types import SimpleNamespace

    client = OllamaClient.__new__(OllamaClient)
    client._client = SimpleNamespace(list=lambda: response)
    return client


def test_models_unwraps_the_sdk_list_response():
    """Regression: ``client.list()`` returns a ListResponse; iterating
    it yields pydantic (key, value) pairs, so ``m.model`` raised
    AttributeError and every caller fell back to an empty list — the
    interactive shell could never list installed models."""

    from types import SimpleNamespace

    client = _client_with_list_response(
        SimpleNamespace(
            models=[
                SimpleNamespace(model="qwen3.5:4b"),
                SimpleNamespace(model="lfm2.5:latest"),
            ]
        )
    )

    assert client.models == ["qwen3.5:4b", "lfm2.5:latest"]
    assert client.provider_name == "ollama"


def test_models_accepts_dict_and_bare_list_shapes():
    """Older SDKs/mocks may return a bare list or a dict, with entries
    as dicts or objects exposing ``model`` or ``name``."""

    from types import SimpleNamespace

    dict_client = _client_with_list_response(
        {"models": [{"model": "a:latest"}, {"name": "b:latest"}]}
    )
    assert dict_client.models == ["a:latest", "b:latest"]

    list_client = _client_with_list_response(
        [SimpleNamespace(model="c:latest"), SimpleNamespace(name="d:latest")]
    )
    assert list_client.models == ["c:latest", "d:latest"]
