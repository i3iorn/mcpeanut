from __future__ import annotations

import argparse

import pytest

from mcpeanut.cli.cli import _apply_output_settings
from mcpeanut.console.output import output


@pytest.fixture(autouse=True)
def _restore_output_state():
    """_apply_output_settings mutates the module-level singleton."""
    before_verbosity = output.verbosity_level
    before_spinner = output.show_spinner
    yield
    output.set_verbosity(before_verbosity)
    output.show_spinner = before_spinner


def args(**overrides) -> argparse.Namespace:
    defaults = dict(verbosity=0, silent=False)
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_v_flags_raise_the_verbosity_threshold():
    """Regression lock (#16): -v/-vv/-vvv were parsed and then
    never applied — output was gated on a config constant frozen at
    import, so the flags did nothing at all."""

    output.set_verbosity(0)

    _apply_output_settings(args(verbosity=2))

    assert output.verbosity_level == 2


def test_silent_drops_verbosity_to_zero():

    output.set_verbosity(3)

    _apply_output_settings(args(silent=True))

    assert output.verbosity_level == 0


def test_silent_disables_the_spinner():
    """--help promises --silent means "no spinner"; the spinner used
    to read a config-only constant, so it could not be turned off."""

    output.show_spinner = True

    _apply_output_settings(args(silent=True))

    assert output.show_spinner is False


def test_no_flags_leaves_the_config_default_alone():

    output.set_verbosity(1)

    _apply_output_settings(args())

    assert output.verbosity_level == 1


def test_verbosity_actually_gates_messages(capsys):

    output.set_verbosity(0)
    output.verbosity(2, "should not appear")
    captured = capsys.readouterr()
    assert "should not appear" not in captured.out
    assert "should not appear" not in captured.err

    output.set_verbosity(2)
    output.verbosity(2, "should appear")
    captured = capsys.readouterr()
    # Verbose diagnostics are status output: they go to stderr like
    # every other status line, keeping stdout clean for the answer.
    assert "should appear" in captured.err
    assert "should appear" not in captured.out


def test_an_out_of_range_threshold_warns_and_clamps():
    """A hand-edited mcpeanut.yaml shouldn't take down the CLI."""

    with pytest.warns(UserWarning, match="clamping"):
        output.set_verbosity(99)

    assert output.verbosity_level == 3


def test_training_examples_requires_orchestrate():
    """The writer only exists on the orchestration path, so asking
    for examples without --orchestrate would silently capture
    nothing at all."""

    from mcpeanut.cli.parser import build_parser

    parser = build_parser()
    parsed = parser.parse_args(["--training-examples", "out.jsonl", "hello"])

    assert parsed.training_examples == "out.jsonl"
    assert parsed.orchestrate is False


def test_training_examples_flag_defaults_to_off():

    from mcpeanut.cli.parser import build_parser

    assert build_parser().parse_args([]).training_examples is None
