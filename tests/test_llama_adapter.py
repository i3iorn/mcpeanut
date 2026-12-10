"""Llama.cpp adapter message conversion and tool-call dialect
recovery.

Regression context: Nemotron-3.x has no chat handler in
llama-cpp-python, so its native ``tool_code`` reply
(``print(system_info.info())``) came back as assistant *text* and
the tool matcher reported "the model did not propose a tool
call" for a call the model demonstrably made — burning the
step's whole retry budget and a replan. The adapter now recovers
that dialect (AST-parsed, known tools, literal arguments only)
when the native parse finds nothing.
"""

from __future__ import annotations

import pytest

from peanut_core.messages import NeutralToolCall, tool_result_message
from peanut_core.tools import ToolDefinition
from peanut_providers.llama_cpp import (
    LlamaCppClient,
    _parse_python_tool_calls,
    _parse_tagged_tool_calls,
    _parse_template_tool_calls,
)
from peanut_providers.settings import ModelSettings


KNOWN = {"system_info.info", "read_file", "get_webpage"}


def make_client(model=None) -> LlamaCppClient:
    """A client without the GGUF load: the conversion methods under
    test are stateless, and chat() tests inject a stub model."""

    client = object.__new__(LlamaCppClient)
    client._config = ModelSettings(model="unused.gguf")
    client._model = model
    return client


def completion(content: str = "", tool_calls=None) -> dict:
    message = {"content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message}]}


# ---------------------------------------------------------------
# python (tool_code) dialect
# ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "tool_code\nprint(system_info.info())",
        "tool_code print(system_info.info())",
        "```tool_code\nprint(system_info.info())\n```",
        "print(system_info.info())",
        "system_info.info()",
    ],
)
def test_python_dialect_recovers_dotted_zero_arg_calls(text):
    calls = _parse_python_tool_calls(text, KNOWN)

    assert len(calls) == 1
    assert calls[0].name == "system_info.info"
    assert calls[0].arguments == {}


def test_python_dialect_recovers_literal_keyword_arguments():
    calls = _parse_python_tool_calls(
        "print(read_file(path='a.txt', start_line=2, binary=False, tags=['x'], opts={'k': None}))",
        KNOWN,
    )

    assert calls[0].arguments == {
        "path": "a.txt",
        "start_line": 2,
        "binary": False,
        "tags": ["x"],
        "opts": {"k": None},
    }


def test_python_dialect_rejects_unknown_tools_and_positional_args():
    assert _parse_python_tool_calls("print(rm_rf('/'))", KNOWN) == ()
    assert _parse_python_tool_calls("print(read_file('a.txt'))", KNOWN) == ()


def test_python_dialect_rejects_non_literal_arguments_and_prose():
    # A bare name is not a literal: binding it would be guessing.
    assert _parse_python_tool_calls("print(read_file(path=some_var))", KNOWN) == ()
    assert _parse_python_tool_calls("I would call the tool now.", KNOWN) == ()
    assert _parse_python_tool_calls("print(system_info.info())\nthen I wait", KNOWN) == ()
    # Nothing is ever executed: an import statement is not a call.
    assert _parse_python_tool_calls("import os\nprint(system_info.info())", KNOWN) == ()


def test_python_dialect_recovers_multiple_calls():
    calls = _parse_python_tool_calls(
        "print(read_file(path='a'))\nprint(get_webpage(url='https://x'))",
        KNOWN,
    )

    assert [c.name for c in calls] == ["read_file", "get_webpage"]
    assert [c.id for c in calls] == ["call_0", "call_1"]


# ---------------------------------------------------------------
# <tool_call> JSON dialect
# ---------------------------------------------------------------


def test_tagged_dialect_recovers_json_calls():
    calls = _parse_tagged_tool_calls(
        '<tool_call>{"name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>',
        KNOWN,
    )

    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert calls[0].arguments == {"path": "a.txt"}


def test_tagged_dialect_rejects_unknown_tools():
    calls = _parse_tagged_tool_calls(
        '<tool_call>{"name": "nope", "arguments": {}}</tool_call>', KNOWN
    )
    assert calls == ()


# ---------------------------------------------------------------
# <|tool_call|> template-token dialect (observed live from
# Nemotron-3.5 under llama-cpp-python: no handler registered for
# its template, so the tokens surface as content verbatim)
# ---------------------------------------------------------------


def test_template_dialect_recovers_zero_arg_calls():
    calls = _parse_template_tool_calls(
        "<|tool_call>call:system_info.info{}<tool_call|>", KNOWN
    )

    assert len(calls) == 1
    assert calls[0].name == "system_info.info"
    assert calls[0].arguments == {}


def test_template_dialect_recovers_json_arguments():
    calls = _parse_template_tool_calls(
        '<|tool_call>call:get_webpage{"url": "https://example.com"}<tool_call|>',
        KNOWN,
    )

    assert calls[0].name == "get_webpage"
    assert calls[0].arguments == {"url": "https://example.com"}


def test_template_dialect_rejects_unknown_tools():
    assert _parse_template_tool_calls(
        "<|tool_call>call:nope{}<tool_call|>", KNOWN
    ) == ()


def test_template_dialect_recovers_nemotron_rendered_path_argument():
    """Regression (live transcript): Nemotron renders arguments as
    ``{path:<|"|>C:\\Users\\...<|"|>}`` — unquoted key, token-quote
    delimiters, raw backslashes. Strict JSON parsing rejects the
    whole call, so 'Change directory to C:\\...' failed every
    matcher attempt while zero-argument calls near it succeeded."""

    calls = _parse_template_tool_calls(
        '<|tool_call>call:change_directory{path:<|"|>'
        r"C:\Users\micro\Code\Projects\mcpeanut"
        '<|"|>}<tool_call|>',
        {"change_directory"},
    )

    assert len(calls) == 1
    assert calls[0].arguments == {
        "path": r"C:\Users\micro\Code\Projects\mcpeanut"
    }


def test_template_dialect_recovers_mixed_literal_kinds():
    calls = _parse_template_tool_calls(
        '<|tool_call>call:read_file{path:<|"|>a.txt<|"|>,count:3,flag:true,'
        'ratio:1.5,items:[1,<|"|>two<|"|>],nested:{k:<|"|>v<|"|>},'
        "missing:null}<tool_call|>",
        KNOWN,
    )

    assert calls[0].arguments == {
        "path": "a.txt",
        "count": 3,
        "flag": True,
        "ratio": 1.5,
        "items": [1, "two"],
        "nested": {"k": "v"},
        "missing": None,
    }


def test_python_dialect_recovers_raw_backslash_paths():
    """``path="C:\\Users\\..."`` as typed is a unicodeescape error
    for ast.parse; the call was discarded wholesale."""

    calls = _parse_python_tool_calls(
        'tool_code\nprint(read_file(path="' + r"C:\Users\micro\file.txt" + '"))',
        KNOWN,
    )

    assert len(calls) == 1
    assert calls[0].arguments == {"path": r"C:\Users\micro\file.txt"}


def test_tagged_dialect_tolerates_raw_backslash_paths():
    calls = _parse_tagged_tool_calls(
        '<tool_call>{"name": "read_file", "arguments": {"path": "'
        + r"C:\Users\micro\file.txt"
        + '"}}</tool_call>',
        KNOWN,
    )

    assert len(calls) == 1
    assert calls[0].arguments == {"path": r"C:\Users\micro\file.txt"}


# ---------------------------------------------------------------
# _to_provider_message integration
# ---------------------------------------------------------------


def test_dialect_reply_becomes_a_tool_call_not_prose():
    client = make_client()
    message = client._to_provider_message(
        completion("tool_code\n    print(system_info.info())"), KNOWN
    )

    assert message.has_tool_calls
    assert message.tool_calls[0].name == "system_info.info"
    assert message.content == ""


def test_native_tool_calls_still_parse_first():
    client = make_client()
    message = client._to_provider_message(
        completion(
            tool_calls=[
                {
                    "id": "call_9",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "a.txt"}',
                    },
                }
            ]
        ),
        KNOWN,
    )

    assert message.tool_calls[0].id == "call_9"
    assert message.tool_calls[0].arguments == {"path": "a.txt"}


def test_plain_prose_stays_prose():
    client = make_client()
    message = client._to_provider_message(
        completion("I do not have browser access."), KNOWN
    )

    assert not message.has_tool_calls
    assert message.content == "I do not have browser access."


# ---------------------------------------------------------------
# Outbound conversion
# ---------------------------------------------------------------


def test_prepare_message_keeps_tool_attribution():
    client = make_client()
    prepared = client._prepare_message(
        [
            tool_result_message(
                "file contents",
                tool_call_id="call_0",
                name="read_file",
            )
        ]
    )

    assert prepared[0]["name"] == "read_file"
    assert prepared[0]["tool_call_id"] == "call_0"


def test_prepare_tool_call_uses_openai_shape():
    client = make_client()
    rendered = client._prepare_tool_call(
        NeutralToolCall(id="call_1", name="read_file", arguments={"path": "a"})
    )

    assert rendered["id"] == "call_1"
    assert rendered["type"] == "function"
    assert rendered["function"]["name"] == "read_file"
    # Mapping, not a JSON string: templates render it themselves.
    assert rendered["function"]["arguments"] == {"path": "a"}


# ---------------------------------------------------------------
# chat() passes modern tools=
# ---------------------------------------------------------------


class _StubModel:
    def __init__(self):
        self.kwargs = None

    def create_chat_completion(self, **kwargs):
        self.kwargs = kwargs
        return completion("tool_code\nprint(system_info.info())")


def test_chat_passes_tools_param_and_recovers_dialect():
    model = _StubModel()
    client = make_client(model=model)
    tools = [
        ToolDefinition(
            name="system_info.info",
            description="info",
            input_schema={"type": "object", "properties": {}},
        )
    ]

    message = client.chat(
        messages=[{"role": "user", "content": "hi"}],
        tools=tools,
        system="be helpful",
    )

    assert "functions" not in model.kwargs
    assert model.kwargs["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "system_info.info",
                "description": "info",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    assert model.kwargs["messages"][0]["role"] == "system"
    assert message.has_tool_calls
    assert message.tool_calls[0].name == "system_info.info"
