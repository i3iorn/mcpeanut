from __future__ import annotations

import datetime

from mcpeanut.agent.runtime_context import (
    render_runtime_context,
    runtime_context,
    with_runtime_context,
)


def test_runtime_context_carries_todays_date():
    assert runtime_context()["current_date"] == datetime.date.today().isoformat()


def test_render_produces_key_value_lines():
    assert render_runtime_context() == (
        f"current_date: {datetime.date.today().isoformat()}"
    )


def test_with_runtime_context_appends_and_keeps_the_prompt_first():
    """The stage's own instructions must stay the first thing the
    model reads; the shared facts are appended, not prepended."""

    combined = with_runtime_context("You are a planner.")

    assert combined.startswith("You are a planner.")
    assert datetime.date.today().isoformat() in combined
