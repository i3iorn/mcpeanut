"""Tolerant JSON extraction for small / reasoning model outputs.

Small local models often wrap otherwise-valid JSON in reasoning blocks,
Markdown fences, a sentence of prose, or trailing commentary. They also
occasionally emit Python-style literals or trailing commas. The parsers
here extract the JSON payload instead of rejecting the whole turn, while
keeping failures explicit when no usable value exists.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

# Tags are written with escapes so the literal angle-bracket forms survive
# editing pipelines that normalize XML-like markup.
_THINK_TAG_RE = re.compile(
    r"(?is)\x3c(?:think|thinking)\x3e.*?\x3c/(?:think|thinking)\x3e"
)
_THINK_OPEN_RE = re.compile(r"(?is)\x3c(?:think|thinking)\x3e")
_FENCE_RE = re.compile(r"(?s)```[ \t]*(?:json|JSON)?\s*(.*?)```")
_OPEN_FENCE_RE = re.compile(r"(?s)^```[ \t]*(?:json|JSON)?\s*")
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


class JSONExtractionError(ValueError):
    """No JSON object/array could be extracted from the model output."""


def strip_reasoning(text: str) -> str:
    """Remove reasoning-model scratchpads (closed or unclosed)."""

    cleaned = _THINK_TAG_RE.sub("", text or "")
    # An unclosed reasoning tag means the response was truncated before the
    # visible answer; keep whatever meaningful content precedes it, otherwise
    # treat the response as having no visible payload.
    while _THINK_OPEN_RE.search(cleaned):
        match = _THINK_OPEN_RE.search(cleaned)
        before = cleaned[: match.start()].strip()
        cleaned = before
    return cleaned.strip()


def _balanced_candidates(text: str, limit: int = 4) -> list[str]:
    """Extract balanced {...} / [...] substrings, respecting strings."""

    candidates: list[str] = []
    length = len(text)
    for start in range(length):
        opener = text[start]
        if opener not in "{[":
            continue
        stack: list[str] = []
        in_string: str | None = None
        escaped = False
        for index in range(start, length):
            char = text[index]
            if in_string is not None:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == in_string:
                    in_string = None
                continue
            if char in ('"', "'"):
                in_string = char
            elif char in "{[":
                stack.append(char)
            elif char in "}]":
                if not stack:
                    break
                expected = "{" if char == "}" else "["
                # Be forgiving: mismatched closers end this attempt.
                if stack[-1] != expected:
                    break
                stack.pop()
                if not stack:
                    candidates.append(text[start : index + 1])
                    if len(candidates) >= limit:
                        return candidates
                    break
    return candidates


def _try_parse(candidate: str) -> Any:
    candidate = candidate.strip()
    if not candidate:
        return None

    attempts = [candidate]
    repaired = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    if repaired != candidate:
        attempts.append(repaired)

    for attempt in attempts:
        try:
            return json.loads(attempt)
        except (json.JSONDecodeError, TypeError):
            pass

    # Python-style single quotes / True / False / None fallback.
    try:
        value = ast.literal_eval(candidate)
    except (ValueError, SyntaxError):
        return None
    if isinstance(value, (dict, list)):
        return value
    return None


def extract_json_value(raw: str) -> Any:
    """Extract the first usable JSON object/array from model output."""

    text = strip_reasoning(raw).strip()
    if not text:
        raise JSONExtractionError("model returned an empty response")

    candidates: list[str] = []

    fenced = [match.group(1).strip() for match in _FENCE_RE.finditer(text)]
    # Prefer fenced payloads, then the whole cleaned text, then balanced
    # substrings found inside surrounding prose.
    candidates.extend(fenced)
    candidates.append(text)
    stripped_open_fence = _OPEN_FENCE_RE.sub("", text).strip()
    if stripped_open_fence.endswith("```"):
        stripped_open_fence = stripped_open_fence[:-3].strip()
    if stripped_open_fence and stripped_open_fence != text:
        candidates.append(stripped_open_fence)
    candidates.extend(_balanced_candidates(text))

    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        value = _try_parse(candidate)
        if isinstance(value, (dict, list)):
            return value

    preview = " ".join(text.split())[:160]
    raise JSONExtractionError(
        f"no JSON object/array found in response: {preview!r}"
    )


def extract_json_object(raw: str) -> dict[str, Any]:
    """Like :func:`extract_json_value`, but require a JSON object."""

    value = extract_json_value(raw)
    if not isinstance(value, dict):
        raise JSONExtractionError(
            f"expected a JSON object, got {type(value).__name__}"
        )
    return value
