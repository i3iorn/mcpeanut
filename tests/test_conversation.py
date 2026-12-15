from __future__ import annotations

import pytest

from mcpeanut.agent.conversation import Conversation, ConversationLimits
from peanut_core.messages import NeutralToolCall


def test_system_prompt_is_never_a_message():
    """The system prompt lives out of band; see Conversation's
    docstring for why (providers disagree about where it goes)."""

    conversation = Conversation("be helpful")
    conversation.add_user("hi")

    assert conversation.system_prompt == "be helpful"
    assert all(m["role"] != "system" for m in conversation.messages)


def test_context_extends_the_system_prompt_at_any_point():
    """add_context() must work mid-run, not only before the first
    turn — that was the whole reason it moved out of add()."""

    conversation = Conversation("be helpful")
    conversation.add_user("hi")
    conversation.add_context({"user_id": 42})

    assert "be helpful" in conversation.system_prompt
    assert "user_id: 42" in conversation.system_prompt


def test_context_replaces_rather_than_duplicates_a_repeated_key():
    """Regression lock: add_context() used to append a new line per
    call even when the key was already present, so a caller that
    refreshes the same piece of context every turn (e.g. the current
    date) would accumulate one stale line per turn for the life of
    the conversation."""

    conversation = Conversation("be helpful")
    conversation.add_context({"user_id": 42})
    conversation.add_context({"user_id": 43})

    assert conversation.system_prompt.count("user_id:") == 1
    assert "user_id: 43" in conversation.system_prompt
    assert "user_id: 42" not in conversation.system_prompt


def test_context_value_of_none_removes_the_key():

    conversation = Conversation("be helpful")
    conversation.add_context({"user_id": 42})
    conversation.add_context({"user_id": None})

    assert "user_id" not in conversation.system_prompt


def test_a_tool_message_cannot_be_first():

    conversation = Conversation()

    with pytest.raises(ValueError, match="cannot be the first"):
        conversation.add_tool_result("result", tool_call_id="call_0")


def test_empty_user_prompt_is_rejected():

    conversation = Conversation()

    with pytest.raises(ValueError):
        conversation.add_user("   ")


def test_assistant_message_needs_content_or_tool_calls():

    conversation = Conversation()
    conversation.add_user("hi")

    with pytest.raises(ValueError, match="content, tool calls, or both"):
        conversation.add_assistant()


def test_assistant_message_may_be_textless_with_tool_calls():
    """The normal shape of a tool-calling turn: no prose at all."""

    conversation = Conversation()
    conversation.add_user("hi")

    call = NeutralToolCall(id="call_0", name="search", arguments={})
    conversation.add_assistant("", (call,))

    assistant = conversation.messages[-1]

    assert assistant["content"] == ""
    assert assistant["tool_calls"] == (call,)


def test_tool_result_requires_a_call_id():

    conversation = Conversation()
    conversation.add_user("hi")
    conversation.add_assistant("", (NeutralToolCall(id="c", name="x", arguments={}),))

    with pytest.raises(ValueError, match="tool_call_id"):
        conversation.add_tool_result("done", tool_call_id="   ")


def test_tool_calls_round_trip_through_add_message():
    """add_message() must not silently drop tool_calls — that was
    the original defect: history erased what the model asked for."""

    conversation = Conversation()
    conversation.add_user("hi")

    calls = (
        NeutralToolCall(id="call_0", name="search", arguments={"q": "a"}),
        NeutralToolCall(id="call_1", name="lookup", arguments={"q": "b"}),
    )

    conversation.add_message(
        {"role": "assistant", "content": "", "tool_calls": calls}
    )

    stored = conversation.messages[-1]["tool_calls"]

    assert stored == calls


def test_truncation_keeps_the_newest_messages():

    conversation = Conversation(limits=ConversationLimits(max_messages=3))
    conversation.add_user("first")

    for i in range(5):
        conversation.add_assistant(f"reply {i}")
        conversation.add_user(f"follow-up {i}")

    assert len(conversation.messages) == 3
    assert conversation.messages[-1]["content"] == "follow-up 4"


def test_only_assistant_messages_may_carry_tool_calls():

    conversation = Conversation()
    conversation.add_user("hi")

    call = NeutralToolCall(id="c", name="x", arguments={})

    with pytest.raises(ValueError, match="only assistant messages"):
        conversation.add_message(
            {"role": "user", "content": "hi", "tool_calls": (call,)}
        )


def test_system_role_message_is_rejected():
    """System content must go through system_prompt/add_context,
    never through add_message — that split is the whole point."""

    conversation = Conversation()

    with pytest.raises(ValueError, match="out of band"):
        conversation.add_message({"role": "system", "content": "nope"})


def test_truncation_preserves_tool_call_and_result_pairing():
    """Dropping old messages must never orphan a tool_call or leave a
    tool result at the front of the conversation."""

    conversation = Conversation(limits=ConversationLimits(max_messages=4))
    call = NeutralToolCall(id="call_1", name="search", arguments={})

    conversation.add_user("first")
    conversation.add_assistant(tool_calls=(call,))
    conversation.add_tool_result("result-1", tool_call_id="call_1", name="search")
    conversation.add_user("second")
    conversation.add_assistant(tool_calls=(call,))
    conversation.add_tool_result("result-2", tool_call_id="call_1", name="search")

    messages = conversation.messages
    assert len(messages) == 3
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
    assert messages[1]["tool_calls"][0].id == "call_1"
    assert messages[2]["role"] == "tool"
    assert messages[2]["tool_call_id"] == "call_1"


def test_truncation_by_token_budget_drops_whole_exchanges():
    """A long tool-using turn is trimmed at token boundaries without
    breaking the remaining exchange."""

    conversation = Conversation(
        limits=ConversationLimits(max_messages=100, max_tokens=60)
    )
    call = NeutralToolCall(id="call_1", name="search", arguments={})

    conversation.add_user("question")
    conversation.add_assistant(tool_calls=(call,))
    conversation.add_tool_result("x" * 200, tool_call_id="call_1", name="search")
    conversation.add_assistant("final short answer")

    messages = conversation.messages
    assert messages[0]["role"] == "user"
    if len(messages) > 1:
        assert messages[1]["role"] != "tool"


def test_estimate_helpers_cover_system_text_and_tool_schemas():
    from mcpeanut.agent.conversation import (
        estimate_text_tokens,
        estimate_tool_schema_tokens,
    )
    from peanut_tools import ToolDefinition

    assert estimate_text_tokens("") == 0
    assert estimate_text_tokens("x" * 400) > 50
    tool = ToolDefinition(
        name="search",
        description="Find records by query.",
        input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
    )
    tokens = estimate_tool_schema_tokens((tool,))
    assert tokens > 0
    assert estimate_tool_schema_tokens(()) == 0


def test_trim_for_request_accounts_for_extra_system_and_tool_tokens():
    conversation = Conversation(
        limits=ConversationLimits(max_messages=100, max_tokens=500)
    )
    for i in range(6):
        conversation.add_user(f"question {i} " + ("q" * 120))
        conversation.add_assistant(f"answer {i} " + ("a" * 120))
    assert conversation.estimated_tokens > 300

    removed = conversation.trim_for_request(extra_tokens=420)
    assert removed > 0
    assert conversation.estimated_tokens + 420 <= 500 or len(conversation.messages) <= 1


def test_trimming_distills_dropped_turn_into_session_notes():
    conversation = Conversation(
        limits=ConversationLimits(max_messages=3, max_session_notes_chars=500)
    )
    conversation.add_user("remember alpha fact")
    conversation.add_assistant("noted alpha")
    conversation.add_user("second question")
    conversation.add_assistant("second answer")
    conversation.add_user("third question")

    assert all("alpha" not in str(m.get("content", "")) for m in conversation.messages)
    assert "alpha" in conversation.session_notes
    assert "session_notes:" in conversation.system_prompt
    assert "remember alpha fact" in conversation.system_prompt


def test_trimming_preserves_dropped_tool_result_in_notes():
    conversation = Conversation(
        limits=ConversationLimits(max_messages=4, max_session_notes_chars=500)
    )
    call = NeutralToolCall(id="c1", name="search", arguments={"q": "x"})
    conversation.add_user("question")
    conversation.add_assistant(tool_calls=(call,))
    conversation.add_tool_result(
        "TOOL-SECRET-42", tool_call_id="c1", name="search"
    )
    conversation.add_assistant("answer")
    conversation.add_user("next question")

    assert conversation.session_notes
    assert "TOOL-SECRET-42" in conversation.session_notes
    assert "Tool search" in conversation.session_notes
    assert "session_notes:" in conversation.system_prompt


def test_session_notes_are_bounded_and_cleared():
    conversation = Conversation(
        limits=ConversationLimits(
            max_messages=2, max_session_notes_chars=80
        )
    )
    for i in range(5):
        conversation.add_user(f"user fact {i} " + "u" * 80)
        conversation.add_assistant(f"assistant fact {i} " + "a" * 80)

    assert len(conversation.session_notes) <= 80
    assert conversation.session_notes

    conversation.clear_history()
    assert conversation.session_notes == ""
    assert "session_notes:" not in conversation.system_prompt
