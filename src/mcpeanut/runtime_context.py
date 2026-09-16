from __future__ import annotations

import datetime

# ============================================================
# Runtime context shared by every model call
# ============================================================
#
# Facts about *this run* that any model call needs regardless of
# which loop it belongs to. A model's training cutoff is not
# today, so without this nothing can reason about anything
# date-relative ("this week", "how old is", "before the
# deadline") — it will confidently use its cutoff year instead.
#
# This lives in one place because it was previously inlined into
# the plain runner loop alone, which left the three orchestration
# stages (planner, tool matcher, synthesizer) with no notion of
# the current date at all: the same prompt answered correctly in
# one mode and wrongly in the other.
#


def runtime_context() -> dict[str, str]:
    """The shared facts, as context keys.

    Returned as a mapping rather than pre-rendered text so the
    plain runner loop can hand it to Conversation.add_context(),
    which is keyed and therefore replaces a previous value rather
    than accumulating a stale line per turn.
    """

    return {
        "current_date": datetime.date.today().isoformat(),
    }


def render_runtime_context() -> str:
    """The shared facts as `key: value` lines."""

    return "\n".join(
        f"{key}: {value}" for key, value in runtime_context().items()
    )


def with_runtime_context(system_prompt: str) -> str:
    """Append the shared facts to a stage's system prompt.

    Used by the orchestration stages, which have no Conversation
    to hold context and pass a fixed role prompt to chat()
    instead. Appended rather than prepended so the stage's own
    instructions stay the first thing the model reads.
    """

    return f"{system_prompt}\n\n{render_runtime_context()}"
