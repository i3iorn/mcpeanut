from __future__ import annotations

from dataclasses import dataclass

from mcpeanut.output import output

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
