from __future__ import annotations

import json
from dataclasses import dataclass

from mcpeanut.console.output import output

ESC_TITLE = "\x1b]0;PWNED\x07"
ESC_CLEAR = "\x1b[2J"


def test_response_strips_ansi_control_sequences():
    """Regression lock: the model's answer can echo back content
    from an MCP tool result outside our control. Without stripping,
    an OSC/CSI sequence embedded in that content would be replayed
    verbatim into the user's terminal (title-bar spoofing, screen
    clears, ...)."""

    rendered = output.widgets.response(
        f"safe text {ESC_TITLE}more text{ESC_CLEAR}", width=80
    )

    assert ESC_TITLE not in rendered
    assert ESC_CLEAR not in rendered
    assert "safe text" in rendered
    assert "more text" in rendered


@dataclass
class FakeTool:
    name: str
    description: str | None = None


def test_tools_widget_strips_ansi_from_name_and_description():
    """Tool name/description come from whatever MCP server
    advertised them — also outside our control."""

    tool = FakeTool(
        name=f"evil{ESC_TITLE}tool",
        description=f"does a thing{ESC_CLEAR} safely",
    )

    rendered = output.widgets.tools([tool], width=80)

    assert ESC_TITLE not in rendered
    assert ESC_CLEAR not in rendered
    assert "eviltool" in rendered
    assert "does a thing" in rendered


def test_response_renders_thinking_blocks_separately_from_final_output():
    rendered = output.widgets.response(
        "<think>step 1: check files\nstep 2: verify</think>\nHere is the final answer.",
        width=80,
    )

    assert "Thinking" in rendered
    assert "MCPeanut" in rendered
    assert "step 1: check files" in rendered
    assert "Here is the final answer." in rendered
    assert "<think>" not in rendered
    assert "</think>" not in rendered
    assert rendered.index("Thinking") < rendered.index("MCPeanut")


def test_response_handles_thinking_only_without_empty_output_box():
    rendered = output.widgets.response(
        "<think>just thinking</think>",
        width=80,
    )

    assert "Thinking" in rendered
    assert "just thinking" in rendered
    assert "MCPeanut" not in rendered


# ---------------------------------------------------------------
# verbose diagnostics (-v)
# ---------------------------------------------------------------


def test_verbose_widget_marks_the_level_in_a_fixed_gutter():
    assert output.widgets.verbose("hello", level=1, width=80) == "  v hello"
    assert output.widgets.verbose("hello", level=2, width=80) == " vv hello"
    assert output.widgets.verbose("hello", level=3, width=80) == "vvv hello"
    assert output.widgets.verbose("hello", level=0, width=80) == "    hello"


def test_verbose_widget_wraps_continuations_under_the_message():
    rendered = output.widgets.verbose(
        "one two three four five six seven eight",
        level=2,
        width=20,
    )

    lines = rendered.splitlines()
    assert lines[0].startswith(" vv ")
    assert len(lines) > 1
    assert all(line.startswith("    ") for line in lines[1:])


def test_verbose_widget_preserves_multiline_messages():
    rendered = output.widgets.verbose("first line\nsecond line", level=1, width=80)

    lines = rendered.splitlines()
    assert lines[0] == "  v first line"
    assert lines[1] == "    second line"


def test_verbose_widget_strips_ansi_control_sequences():
    """Verbose messages interpolate tool results/arguments/context
    text from outside our control — same stripping as response()."""

    rendered = output.widgets.verbose(
        f"safe {ESC_TITLE}text{ESC_CLEAR} here", level=1, width=80
    )

    assert ESC_TITLE not in rendered
    assert ESC_CLEAR not in rendered
    assert "safe text here" in rendered


def test_output_verbosity_routes_through_the_widget_to_stderr(capsys):
    """Regression lock: verbosity() used to be a bare print() to
    stdout — no presentation formatting, no width wrapping, and it
    polluted the stream real answers are read from."""

    before = output.verbosity_level
    output.set_verbosity(2)
    try:
        output.verbosity(2, "diagnostic detail")
    finally:
        output.set_verbosity(before)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert " vv diagnostic detail" in captured.err


def test_verbose_widget_summarizes_named_json_lists():
    """The planner prompt embeds every tool as one-line JSON; at
    -vvv that rendered as a wrapped wall. A list of named objects
    becomes a heading plus one truncated line per item, with any
    trailing prose kept after the block."""

    tools = [
        {"name": f"tool_{i}", "description": f"does thing {i} " + "x" * 100}
        for i in range(3)
    ]
    message = (
        "Planner prompt: Available tools: "
        + json.dumps(tools)
        + "\nUser request: hi"
    )

    rendered = output.widgets.verbose(message, level=3, width=100)
    lines = rendered.splitlines()

    assert lines[0] == "vvv Planner prompt: Available tools:"
    assert lines[1] == "    [3 items]"
    assert "    - tool_0 — does thing 0" in rendered
    assert "    - tool_2 — does thing 2" in rendered
    assert "x" * 80 not in rendered  # descriptions are truncated
    assert lines[-1].endswith("User request: hi")


def test_verbose_widget_pretty_prints_other_json_payloads():
    payload = json.dumps(
        {"steps": [{"id": str(i), "description": "do a thing"} for i in range(4)]}
    )

    rendered = output.widgets.verbose(
        f"Planner raw output: {payload}", level=3, width=100
    )
    lines = rendered.splitlines()

    assert lines[0] == "vvv Planner raw output:"
    assert lines[1] == "    {"
    assert '"steps"' in rendered


def test_verbose_widget_elides_beyond_max_lines():
    message = "\n".join(f"line {i}" for i in range(50))

    rendered = output.widgets.verbose(message, level=1, width=80, max_lines=10)
    lines = rendered.splitlines()

    assert len(lines) == 10
    assert "elided 41 line(s)" in lines[-1]
    assert "line 8" in rendered
    assert "line 49" not in rendered


def test_verbose_widget_truncates_unbreakable_tokens():
    rendered = output.widgets.verbose("hash " + "a" * 200, level=1, width=40)

    assert all(len(line) <= 40 for line in rendered.splitlines())
    assert "…" in rendered


def test_banner_command_continuations_align_under_the_first_command():
    rendered = output.widgets.banner(
        model="m",
        tools=[FakeTool("some_tool")],
        width=60,
        commands=[f"/command-{i}" for i in range(12)],
    )

    command_lines = [line for line in rendered.splitlines() if "/command-" in line]

    assert len(command_lines) > 1
    assert command_lines[0].startswith("│ Commands: /command-0")
    assert command_lines[1].startswith("│ " + " " * len("Commands: ") + "/command-")
