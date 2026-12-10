"""Recovery parsers for tool-call text dialects.

llama-cpp-python picks a chat handler by the model's template
name; several tool-capable templates (Nemotron-3.x is the one hit
in practice) have no handler there, so the model's native tool
call comes back as plain assistant text. When — and only when —
the native parse produced no tool calls, the parsers here recover
those dialects rather than reporting "the model did not propose
a tool call" for a call it demonstrably made. The python dialect
is parsed with `ast`, never eval/exec; see
``_parse_python_tool_calls`` for the acceptance rules.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

from peanut_core.messages import NeutralToolCall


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


# ============================================================
# Tool-call dialect fallback
# ============================================================
#
# llama-cpp-python picks a chat handler by the model's template
# name; several tool-capable templates (Nemotron-3.x is the one
# hit in practice) have no handler there, so the model's native
# tool call comes back as plain assistant text, in one of two
# shapes: the python ``tool_code`` form
# (``tool_code\nprint(system_info.info())``), its raw template
# tokens (``<|tool_call>call:system_info.info{}<tool_call|>``),
# or — in other templates — ``<tool_call>{json}</tool_call>``.
# When — and only when — the native parse produced no tool calls,
# recover those dialects here rather than reporting "the model
# did not propose a tool call" for a call it demonstrably made.
#
# The python dialect is parsed with `ast`, never eval/exec:
# a statement is accepted only as a call to a *known* tool whose
# arguments are all literal values (keywords, or a ``**{...}``
# literal), and the reply is claimed as tool calls only when
# every top-level statement is such a call — prose that happens
# to parse stays prose.
#

_TOOL_CALL_TAG_RE = re.compile(
    r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE
)
_TEMPLATE_TOOL_CALL_RE = re.compile(
    r"<\|tool_call>(.*?)<tool_call\|>", re.DOTALL
)

_TOKEN_QUOTE = '<|"|>'

# Backslashes that do not introduce a quote/backslash escape or a
# hex escape. Used only by the *fallback* repairs below: they run
# solely after strict parsing has already failed, which means the
# payload is raw-typed text (a Windows path typed as-is), where
# ``\f`` in ``\file``, ``\n`` in ``\new``, ``\t`` in ``\temp`` are
# literal backslash-letter pairs — paths — far more often than
# intended control characters. Interpreting them literally is
# the recovery that matches what the model meant.
_INVALID_JSON_ESCAPE_RE = re.compile(r'\\(?!(?:[\"\\/]|u[0-9a-fA-F]{4}))')

_INVALID_PYTHON_ESCAPE_RE = re.compile(
    r"\\(?!(?:[\"'\\]|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|N\{[^}]*\}))"
)


def _loads_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object, tolerating raw-typed backslashes.

    Models writing Windows paths into JSON arguments routinely
    emit them single-backslashed — invalid JSON escapes (``\\U``)
    that make strict parsing reject the whole call, and valid-
    looking ones (``\\f`` in ``\\file``) that strict parsing
    silently corrupts into control characters. The fallback
    doubles every backslash that is not a quote/backslash/hex
    escape, recovering the literal text the model typed; it only
    runs when strict parsing has already failed.
    """

    try:
        parsed = json.loads(text)
    except ValueError:
        try:
            parsed = json.loads(_INVALID_JSON_ESCAPE_RE.sub(r"\\\\", text))
        except ValueError:
            return None

    return parsed if isinstance(parsed, dict) else None


def _strip_tool_code_wrapper(text: str) -> str:
    stripped = text.strip()

    if stripped.startswith("```"):
        lines = stripped.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    elif stripped[:9].lower() == "tool_code":
        stripped = stripped[9:].lstrip()

    return stripped


def _dotted_call_name(node: ast.expr) -> str | None:
    parts: list[str] = []
    current: ast.expr = node

    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value

    if isinstance(current, ast.Name):
        parts.append(current.id)
        return ".".join(reversed(parts))

    return None


def _parse_python_tool_calls(
    text: str,
    known_tool_names: set[str] | None,
) -> tuple[NeutralToolCall, ...]:
    source = _strip_tool_code_wrapper(text)

    try:
        tree = ast.parse(source)
    except SyntaxError:
        # A Windows path typed into a string literal —
        # ``path="C:\Users\..."`` — is a unicodeescape error at
        # parse time, and the whole call was being discarded for
        # one bad backslash. Doubling only the backslashes that
        # introduce no valid Python escape restores the literal
        # the model meant, then parse once more.
        repaired = _INVALID_PYTHON_ESCAPE_RE.sub(r"\\\\", source)
        if repaired == source:
            return ()
        try:
            tree = ast.parse(repaired)
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            return ()
    except (ValueError, MemoryError, RecursionError):
        return ()

    if not tree.body:
        return ()

    calls: list[NeutralToolCall] = []

    for statement in tree.body:
        if not isinstance(statement, ast.Expr):
            return ()

        candidates = _tool_call_nodes(statement.value)

        if candidates is None:
            return ()

        for call_node in candidates:
            parsed = _call_node_to_tool_call(call_node, known_tool_names, len(calls))
            if parsed is None:
                return ()
            calls.append(parsed)

    return tuple(calls)


def _tool_call_nodes(value: ast.expr) -> list[ast.Call] | None:
    """The tool-call nodes one statement carries, or None if the
    statement is not a call at all.

    The dialect wraps the call the way the model was trained to
    emit it — ``print(tool_name(args))``, the "print it to invoke
    it" convention of pythonic tool formats — so a lone ``print``
    whose arguments are themselves calls unwraps to those inner
    calls. A bare ``tool_name(args)`` statement is already one.
    """

    if not isinstance(value, ast.Call):
        return None

    if (
        _dotted_call_name(value.func) == "print"
        and value.args
        and all(isinstance(arg, ast.Call) for arg in value.args)
        and not value.keywords
    ):
        return list(value.args)

    return [value]


def _call_node_to_tool_call(
    call_node: ast.Call,
    known_tool_names: set[str] | None,
    index: int,
) -> NeutralToolCall | None:
    name = _dotted_call_name(call_node.func)

    if name is None or (
        known_tool_names is not None and name not in known_tool_names
    ):
        return None

    # Positional arguments have no parameter names to bind to;
    # a call written that way is left as prose for the
    # caller's correction loop to address.
    if call_node.args:
        return None

    arguments: dict[str, Any] = {}

    for keyword in call_node.keywords:
        try:
            value = ast.literal_eval(keyword.value)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return None

        if keyword.arg is None:
            if not isinstance(value, dict):
                return None
            arguments.update(value)
        else:
            arguments[keyword.arg] = value

    return NeutralToolCall(
        id=f"call_{index}",
        name=name,
        arguments=arguments,
    )


def _parse_tagged_tool_calls(
    text: str,
    known_tool_names: set[str] | None,
) -> tuple[NeutralToolCall, ...]:
    calls: list[NeutralToolCall] = []

    for match in _TOOL_CALL_TAG_RE.finditer(text):
        payload = _loads_json_object(match.group(1))

        if payload is None:
            continue

        function = payload.get("function")
        source = function if isinstance(function, dict) else payload
        name = source.get("name") or payload.get("name")
        raw_arguments = source.get("arguments", payload.get("arguments", {}))

        if not isinstance(name, str) or (
            known_tool_names is not None and name not in known_tool_names
        ):
            continue

        arguments = _parse_tool_arguments(raw_arguments)

        calls.append(
            NeutralToolCall(
                id=f"call_{len(calls)}",
                name=name,
                arguments=arguments,
            )
        )

    return tuple(calls)


class _DialectObjectParser:
    """Parser for the argument object as Nemotron's template
    actually renders it:

        {path:<|"|>C:\\Users\\me\\proj<|"|>,count:3,flag:true}

    Keys are unquoted, strings are delimited by the ``<|"|>``
    template token instead of quotes (so a Windows path inside
    arrives with raw backslashes — no escape processing applies,
    the text between tokens is the value), and bare literals use
    JSON spellings. This is not JSON and must never be fed to a
    JSON parser expecting it to be; it is only attempted after
    strict (and lenient-escape) JSON parsing has already failed.
    """

    _FAIL = object()

    def __init__(self, text: str) -> None:
        self._text = text
        self._pos = 0

    def parse(self) -> dict[str, Any] | None:
        value = self._parse_object()
        if value is self._FAIL:
            return None
        self._skip_ws()
        return value if self._pos >= len(self._text) else None

    # -- cursor helpers --------------------------------------

    def _peek(self) -> str:
        return self._text[self._pos] if self._pos < len(self._text) else ""

    def _skip_ws(self) -> None:
        while self._peek() and self._peek() in " \t\r\n":
            self._pos += 1

    def _starts_token_quote(self) -> bool:
        return self._text.startswith(_TOKEN_QUOTE, self._pos)

    # -- grammar ---------------------------------------------

    def _parse_object(self) -> Any:
        self._skip_ws()
        if self._peek() != "{":
            return self._FAIL
        self._pos += 1

        result: dict[str, Any] = {}
        self._skip_ws()
        if self._peek() == "}":
            self._pos += 1
            return result

        while True:
            key = self._parse_key()
            if key is self._FAIL:
                return self._FAIL

            self._skip_ws()
            if self._peek() != ":":
                return self._FAIL
            self._pos += 1

            value = self._parse_value()
            if value is self._FAIL:
                return self._FAIL
            result[key] = value

            self._skip_ws()
            if self._peek() == ",":
                self._pos += 1
                continue
            if self._peek() == "}":
                self._pos += 1
                return result
            return self._FAIL

    def _parse_array(self) -> Any:
        self._pos += 1  # consume "["
        result: list[Any] = []

        self._skip_ws()
        if self._peek() == "]":
            self._pos += 1
            return result

        while True:
            value = self._parse_value()
            if value is self._FAIL:
                return self._FAIL
            result.append(value)

            self._skip_ws()
            if self._peek() == ",":
                self._pos += 1
                continue
            if self._peek() == "]":
                self._pos += 1
                return result
            return self._FAIL

    def _parse_key(self) -> Any:
        self._skip_ws()

        if self._starts_token_quote():
            return self._parse_token_string()

        if self._peek() == '"':
            return self._parse_json_string()

        start = self._pos
        while self._peek() and self._peek() not in ":,}":
            self._pos += 1
        key = self._text[start:self._pos].strip()
        return key if key else self._FAIL

    def _parse_value(self) -> Any:
        self._skip_ws()

        if self._starts_token_quote():
            return self._parse_token_string()

        ch = self._peek()
        if ch == "{":
            return self._parse_object()
        if ch == "[":
            return self._parse_array()
        if ch == '"':
            return self._parse_json_string()

        start = self._pos
        while self._peek() and self._peek() not in ",}]":
            self._pos += 1
        token = self._text[start:self._pos].strip()
        if not token:
            return self._FAIL

        try:
            return json.loads(token)
        except ValueError:
            return token

    def _parse_token_string(self) -> Any:
        self._pos += len(_TOKEN_QUOTE)
        end = self._text.find(_TOKEN_QUOTE, self._pos)
        if end == -1:
            return self._FAIL
        value = self._text[self._pos:end]
        self._pos = end + len(_TOKEN_QUOTE)
        return value

    def _parse_json_string(self) -> Any:
        try:
            value, end = json.JSONDecoder().raw_decode(self._text[self._pos:])
        except ValueError:
            return self._FAIL
        if not isinstance(value, str):
            return self._FAIL
        self._pos += end
        return value


def _parse_template_tool_calls(
    text: str,
    known_tool_names: set[str] | None,
) -> tuple[NeutralToolCall, ...]:
    """Recover ``<|tool_call>call:{name}{args}<tool_call|>``.

    The name runs up to the first ``{``. The argument object is
    parsed strictly as JSON first; on failure it falls back to
    the template's own rendering (``_DialectObjectParser``),
    which is what Nemotron actually emits:
    ``{path:<|"|>C:\\path<|"|>}``.
    """

    calls: list[NeutralToolCall] = []

    for match in _TEMPLATE_TOOL_CALL_RE.finditer(text):
        body = match.group(1).strip()
        if body[:5].lower() == "call:":
            body = body[5:].lstrip()

        brace = body.find("{")
        name = (body[:brace] if brace >= 0 else body).strip()
        arguments: dict[str, Any] = {}

        if brace >= 0:
            parsed = _loads_json_object(body[brace:])
            if parsed is None:
                parsed = _DialectObjectParser(body[brace:]).parse()
            if parsed is None:
                continue
            arguments = parsed

        if not name or (
            known_tool_names is not None and name not in known_tool_names
        ):
            continue

        calls.append(
            NeutralToolCall(
                id=f"call_{len(calls)}",
                name=name,
                arguments=arguments,
            )
        )

    return tuple(calls)


def _recover_dialect_tool_calls(
    content: str,
    known_tool_names: set[str] | None,
) -> tuple[NeutralToolCall, ...]:
    return (
        _parse_python_tool_calls(content, known_tool_names)
        or _parse_template_tool_calls(content, known_tool_names)
        or _parse_tagged_tool_calls(content, known_tool_names)
    )
