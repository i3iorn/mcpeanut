"""One-line status bar rendered above the interactive prompt.

The shell reads prompts with builtin ``input()`` — there is no
full-screen layout to pin a bar into, so the bar is printed as a
single dim line immediately before each prompt (the bottom-most
line on screen at any moment while waiting for input).

Everything here is an estimate, and says so: providers return no
token-usage or timing data through the provider seam, so context
size is approximated at ~4 chars/token over the conversation (or,
in orchestrated mode, the recorded turn history) and tok/s from
the last answer's estimated tokens over its wall-clock run time,
tool calls included.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_CHARS_PER_TOKEN = 4
_SEPARATOR = " · "


@dataclass(frozen=True)
class RunStats:
    """Timing of one finished agent run."""

    duration_s: float
    output_chars: int

    @property
    def estimated_tokens(self) -> int:
        return math.ceil(self.output_chars / _CHARS_PER_TOKEN) if self.output_chars else 0

    @property
    def tokens_per_second(self) -> float:
        if self.duration_s <= 0:
            return 0.0
        return self.estimated_tokens / self.duration_s


@dataclass(frozen=True)
class StatusSnapshot:
    """Everything the bar displays, gathered provider-neutrally."""

    provider: str
    model: str
    context_used: int
    context_length: int
    servers_up: int
    servers_total: int
    tools: int
    turns: int
    elapsed_s: float
    last_run: RunStats | None = None


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token."""

    if not text:
        return 0
    return math.ceil(len(text) / _CHARS_PER_TOKEN)


def _message_chars(message: object) -> int:
    chars = len(str(getattr(message, "get", lambda *_: "")("content") or ""))
    for call in getattr(message, "get", lambda *_: {})("tool_calls") or ():
        chars += len(str(getattr(call, "name", "")))
        chars += len(repr(getattr(call, "arguments", {})))
    return chars


def estimate_context_tokens(runner: object) -> int:
    """Estimated tokens in the next request's context.

    Plain mode sends the agent's Conversation (system prompt
    included); orchestrated mode instead feeds the recorded turn
    history to the planner and never appends to _turn_history in
    plain mode, so summing both sources does not double-count.
    """

    chars = 0
    agent = getattr(runner, "agent", None)
    conversation = getattr(agent, "conversation", None)
    if conversation is not None:
        chars += len(str(getattr(conversation, "system_prompt", "") or ""))
        chars += sum(_message_chars(m) for m in conversation.messages)
    for prompt, answer in getattr(runner, "_turn_history", ()) or ():
        chars += len(prompt) + len(answer)
    return math.ceil(chars / _CHARS_PER_TOKEN) if chars else 0


def _call_name(obj: object, method: str) -> str:
    fn = getattr(obj, method, None)
    if callable(fn):
        value = fn()
        return str(value) if value else "?"
    return "?"


def collect_snapshot(
    runner: object,
    *,
    context_length: int,
    turns: int,
    elapsed_s: float,
    last_run: RunStats | None,
) -> StatusSnapshot:
    """Gather the bar's fields from a runner, tolerating doubles
    that lack parts of the live wiring (tests, partial fakes)."""

    agent = getattr(runner, "agent", None)
    provider_obj = getattr(agent, "provider", None)
    provider_name = getattr(provider_obj, "provider_name", None) or _call_name(
        agent, "get_provider_name"
    )
    model = getattr(provider_obj, "model", None) or _call_name(
        agent, "get_model_name"
    )

    mcp = getattr(runner, "mcp", None)
    server_names = list(getattr(mcp, "server_names", ()) or ())
    failed = len(getattr(mcp, "start_failures", ()) or ())

    tools = getattr(runner, "tools", None)
    try:
        tool_count = len(tools) if tools is not None else 0
    except TypeError:
        tool_count = 0

    return StatusSnapshot(
        provider=str(provider_name),
        model=str(model),
        context_used=estimate_context_tokens(runner),
        context_length=context_length,
        servers_up=max(0, len(server_names) - failed),
        servers_total=len(server_names),
        tools=tool_count,
        turns=turns,
        elapsed_s=elapsed_s,
        last_run=last_run,
    )


def _format_elapsed(seconds: float) -> str:
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _segments(snapshot: StatusSnapshot) -> list[str]:
    """Bar segments, most-important first (truncation drops the tail)."""

    identity = f"{snapshot.provider}:{snapshot.model}"
    used = snapshot.context_used
    limit = snapshot.context_length
    pct = round(100 * used / limit) if limit else 0
    segments = [
        identity,
        f"ctx ~{used:,}/{limit:,} ({pct}%)",
        f"mcp {snapshot.servers_up}/{snapshot.servers_total}",
    ]
    if snapshot.servers_total > snapshot.servers_up:
        segments[2] += f" ({snapshot.servers_total - snapshot.servers_up} failed)"
    if snapshot.last_run is not None:
        segments.append(f"~{snapshot.last_run.tokens_per_second:.1f} tok/s")
    segments.append(f"tools {snapshot.tools}")
    segments.append(f"turn {snapshot.turns}")
    segments.append(_format_elapsed(snapshot.elapsed_s))
    return segments


def format_status_line(snapshot: StatusSnapshot, width: int) -> str:
    """Render the bar as one plain line fitting ``width`` columns.

    Optional segments drop from the tail (elapsed, then turns,
    then tools...) before anything is hard-truncated.
    """

    if width < 1:
        return ""
    segments = _segments(snapshot)
    line = _SEPARATOR.join(segments)
    while len(line) > width and len(segments) > 2:
        segments.pop()
        line = _SEPARATOR.join(segments)
    if len(line) > width:
        line = line[: width - 1] + "…"
    return line
