from __future__ import annotations

import json
import logging

from mcpeanut.logging.formatter import JSONLFormatter
from mcpeanut.logging.redaction import is_sensitive_key, redact


# ============================================================
# is_sensitive_key
# ============================================================

def test_exact_sensitive_names_are_flagged():

    for name in ("password", "api_key", "token", "authorization", "secret"):
        assert is_sensitive_key(name)


def test_matching_is_case_insensitive():

    assert is_sensitive_key("API_KEY")
    assert is_sensitive_key("Authorization")
    assert is_sensitive_key("PASSWORD")


def test_dashes_are_normalized_to_underscores():
    """Header-style names (e.g. an HTTP 'Api-Key' header) must be
    caught the same way as their snake_case equivalent."""

    assert is_sensitive_key("api-key")
    assert is_sensitive_key("Access-Token")


def test_suffix_matches_catch_prefixed_field_names():

    assert is_sensitive_key("db_password")
    assert is_sensitive_key("github_token")
    assert is_sensitive_key("stripe_api_key")
    assert is_sensitive_key("client_secret")


def test_unrelated_fields_are_not_flagged():
    """The matching is deliberately conservative: a field that
    merely contains a sensitive-sounding substring, without being an
    exact name or matching a suffix, should not be redacted — over-
    redaction destroys legitimate debugging information just as
    surely as under-redaction leaks secrets."""

    for name in ("tokenizer", "broken_password_reset_flow", "username", "id"):
        assert not is_sensitive_key(name)


# ============================================================
# redact
# ============================================================

def test_redact_replaces_a_sensitive_top_level_value():

    assert redact("hunter2", key="password") == "[REDACTED]"


def test_redact_leaves_a_non_sensitive_value_untouched():

    assert redact("alice", key="username") == "alice"


def test_redact_recurses_into_nested_mappings():

    value = {"user": "alice", "credentials": {"password": "hunter2", "role": "admin"}}

    result = redact(value)

    assert result["user"] == "alice"
    assert result["credentials"] == "[REDACTED]"


def test_redact_recurses_into_a_mapping_value_when_the_key_itself_is_safe():
    """A safe outer key (e.g. "headers") must not shield a
    sensitive field nested inside it."""

    value = {"headers": {"Authorization": "Bearer x", "Accept": "json"}}

    result = redact(value)

    assert result["headers"]["Authorization"] == "[REDACTED]"
    assert result["headers"]["Accept"] == "json"


def test_redact_recurses_into_lists_and_tuples():

    result = redact([{"token": "abc"}, {"name": "ok"}])

    assert result == [{"token": "[REDACTED]"}, {"name": "ok"}]

    assert redact(({"secret": "abc"},)) == [{"secret": "[REDACTED]"}]


def test_redact_does_not_mutate_the_original_mapping():

    original = {"password": "hunter2"}

    redact(original)

    assert original == {"password": "hunter2"}


# ============================================================
# Integration: JSONLFormatter applies redaction to extra fields
# ============================================================

def test_formatter_redacts_a_sensitive_extra_field():

    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="did a thing",
        args=(),
        exc_info=None,
    )
    record.api_key = "sk-super-secret"
    record.tool_name = "search"

    payload = json.loads(JSONLFormatter().format(record))

    assert payload["api_key"] == "[REDACTED]"
    assert payload["tool_name"] == "search"


def test_formatter_redacts_a_nested_secret_inside_an_extra_field():

    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="did a thing",
        args=(),
        exc_info=None,
    )
    record.request_headers = {"Authorization": "Bearer x", "Accept": "json"}

    payload = json.loads(JSONLFormatter().format(record))

    assert payload["request_headers"]["Authorization"] == "[REDACTED]"
    assert payload["request_headers"]["Accept"] == "json"
