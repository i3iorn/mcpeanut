from __future__ import annotations

from types import SimpleNamespace

from mcpeanut.cli.interactive_shell.commands import CommandResult
from mcpeanut.cli.interactive_shell.session import (
    InteractiveSession,
    TerminalPromptSource,
)
from mcpeanut.cli.interactive_shell.status_bar import (
    RunStats,
    StatusSnapshot,
    collect_snapshot,
    estimate_context_tokens,
    estimate_tokens,
    format_status_line,
)
from mcpeanut.console.output import Output, output


def test_estimate_tokens_rounds_up_quarter_chars():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_run_stats_tokens_per_second():
    stats = RunStats(duration_s=2.0, output_chars=40)  # ~10 tokens
    assert stats.estimated_tokens == 10
    assert stats.tokens_per_second == 5.0
    assert RunStats(duration_s=0.0, output_chars=40).tokens_per_second == 0.0


def _snapshot(**overrides) -> StatusSnapshot:
    fields = dict(
        provider="ollama",
        model="lfm2.5:latest",
        context_used=512,
        context_length=32768,
        servers_up=2,
        servers_total=2,
        tools=7,
        turns=3,
        elapsed_s=125.0,
        last_run=RunStats(duration_s=2.0, output_chars=400),
    )
    fields.update(overrides)
    return StatusSnapshot(**fields)


def test_format_status_line_full():
    line = format_status_line(_snapshot(), width=200)
    assert line == (
        "ollama:lfm2.5:latest · ctx ~512/32,768 (2%) · mcp 2/2 "
        "· ~50.0 tok/s · tools 7 · turn 3 · 02:05"
    )


def test_format_status_line_marks_failed_servers():
    line = format_status_line(_snapshot(servers_up=1), width=200)
    assert "mcp 1/2 (1 failed)" in line


def test_format_status_line_omits_tok_s_before_first_run():
    line = format_status_line(_snapshot(last_run=None), width=200)
    assert "tok/s" not in line


def test_format_status_line_drops_tail_segments_before_truncating():
    full = format_status_line(_snapshot(), width=200)
    narrow = format_status_line(_snapshot(), width=len(full) - 10)
    assert len(narrow) <= len(full) - 10
    assert "…" not in narrow
    # Identity and context survive; elapsed (last segment) drops first.
    assert narrow.startswith("ollama:lfm2.5:latest · ctx")
    assert "02:05" not in narrow


def test_format_status_line_hard_truncates_tiny_widths():
    assert format_status_line(_snapshot(), width=0) == ""
    line = format_status_line(_snapshot(), width=10)
    assert len(line) == 10
    assert line.endswith("…")


def _runner(**overrides):
    runner = SimpleNamespace(
        agent=SimpleNamespace(
            provider=SimpleNamespace(provider_name="ollama", model="m1"),
            conversation=SimpleNamespace(
                system_prompt="sys!",
                messages=(
                    {"role": "user", "content": "hello world"},
                    {"role": "assistant", "content": "", "tool_calls": ()},
                ),
            ),
        ),
        mcp=SimpleNamespace(server_names=["a", "b"], start_failures=[("b", "boom")]),
        tools=[1, 2, 3],
        _turn_history=[("prompt", "answer")],
    )
    for key, value in overrides.items():
        setattr(runner, key, value)
    return runner


def test_estimate_context_tokens_sums_conversation_and_turn_history():
    # system (4) + user (11) + turn pair (6 + 6) = 27 chars -> 7 tokens
    assert estimate_context_tokens(_runner()) == 7


def test_collect_snapshot_reads_runner_surface():
    snap = collect_snapshot(
        _runner(), context_length=1024, turns=2, elapsed_s=9.0, last_run=None
    )
    assert (snap.provider, snap.model) == ("ollama", "m1")
    assert (snap.servers_up, snap.servers_total) == (1, 2)
    assert snap.tools == 3


class _ScriptedTerminal(TerminalPromptSource):
    def __init__(self, prompts):
        self._prompts = iter(prompts)

    def next_prompt(self):
        return next(self._prompts, None)


class _Runner:
    context_length = 1024
    max_output_tokens = 256
    _turn_history: tuple = ()

    def __init__(self):
        self.agent = SimpleNamespace(
            provider=SimpleNamespace(provider_name="ollama", model="m1"),
            conversation=SimpleNamespace(system_prompt="", messages=()),
        )
        self.mcp = SimpleNamespace(server_names=["a"], start_failures=[])
        self.tools = [1]

    def run(self, prompt, *, stop=None, use_orchestrator=True):
        return "an answer"


class _Commands:
    def handle(self, prompt, last_answer, **kwargs):
        return CommandResult(handled=False, pass_to_agent=True)


def _patched_bar(monkeypatch, lines):
    monkeypatch.setattr(Output, "is_tty", property(lambda self: True))
    monkeypatch.setattr(output, "status_bar", lines.append)


def test_session_renders_bar_above_each_terminal_prompt(monkeypatch):
    lines: list[str] = []
    _patched_bar(monkeypatch, lines)
    session = InteractiveSession(
        agent=_Runner(),
        commands=_Commands(),
        columns=120,
        show_banner=False,
        prompt_source=_ScriptedTerminal(["hi", None]),
    )

    session.run()

    # Before the first prompt (turn 0, no tok/s yet) and again after
    # the completed turn (turn 1, tok/s present).
    assert len(lines) == 2
    assert "turn 0" in lines[0] and "tok/s" not in lines[0]
    assert "turn 1" in lines[1] and "tok/s" in lines[1]
    assert session._last_run is not None


def test_session_skips_bar_when_disabled(monkeypatch):
    lines: list[str] = []
    _patched_bar(monkeypatch, lines)
    session = InteractiveSession(
        agent=_Runner(),
        commands=_Commands(),
        columns=120,
        show_banner=False,
        prompt_source=_ScriptedTerminal(["hi", None]),
        show_status_bar=False,
    )

    session.run()

    assert lines == []


def test_session_skips_bar_for_non_terminal_prompt_source(monkeypatch):
    lines: list[str] = []
    _patched_bar(monkeypatch, lines)

    class RemoteSource:
        def __init__(self):
            self._prompts = iter(["hi", None])

        def next_prompt(self):
            return next(self._prompts, None)

    session = InteractiveSession(
        agent=_Runner(),
        commands=_Commands(),
        columns=120,
        show_banner=False,
        prompt_source=RemoteSource(),
    )

    session.run()

    assert lines == []
