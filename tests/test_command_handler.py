from __future__ import annotations

from mcpeanut.agent.tools import ToolRegistry
from mcpeanut.cli.interactive_shell.command_handler import CommandHandler

from fakes import FakeProvider, tool_def


def build_handler() -> CommandHandler:
    from mcpeanut.agent.providers import create_provider
    from mcpeanut.agent.providers.settings import ModelSettings

    provider = create_provider(
        "ollama",
        ModelSettings(
            model="model-a",
            context_length=1024,
            max_output_tokens=256,
        ),
    )

    return CommandHandler(
        provider=provider,
        tools=ToolRegistry([tool_def("search")]),
        columns=80,
        show_banner=False,
        feedback_sink=None,
    )


def handle(handler: CommandHandler, prompt: str, last_answer=None):
    return handler.handle(
        prompt, last_answer, context_length=1024, max_output_tokens=256
    )


def test_a_plain_prompt_is_passed_to_the_agent():

    result = handle(build_handler(), "what is the weather")

    assert result.pass_to_agent
    assert not result.handled


def test_an_unknown_command_is_reported_as_an_error():
    """Previously message=[...] with no .error set, so it rendered
    (once render_message stopped silently dropping it) as if it
    had succeeded rather than failed."""

    result = handle(build_handler(), "/frobnicate")

    assert result.handled
    assert not result.pass_to_agent
    assert result.error is not None
    assert "Unknown command: /frobnicate" in result.message[0]


def test_an_unknown_command_close_to_a_real_one_gets_a_suggestion():

    result = handle(build_handler(), "/quiet")

    assert any("Did you mean" in line and "/quit" in line for line in result.message)


def test_model_with_no_argument_does_not_request_a_switch():

    result = handle(build_handler(), "/model")

    assert result.handled
    assert "model" not in result.state


def test_model_with_an_argument_requests_a_switch_via_state():
    """The command function has no reference to AgentRunner, so it
    can only ask the session to perform the switch on its behalf."""

    result = handle(build_handler(), "/model model-b")

    assert result.handled
    assert result.state.get("model") == "model-b"


def test_invalid_shell_syntax_is_reported_as_an_error():

    result = handle(build_handler(), "/model 'unterminated")

    assert result.handled
    assert result.error is not None


def test_a_slash_prefixed_alias_actually_invokes_the_command():
    """Regression lock: aliases are stored without a leading slash
    ("exit", "q", ...) but every command is invoked with one — so
    "/exit" previously reported "Unknown command: /exit" instead of
    quitting, and the bare form ("exit", with no slash) never even
    reached command matching, since a prompt with no leading slash
    is treated as ordinary text. Aliases were unreachable either
    way."""

    result = handle(build_handler(), "/exit")

    assert result.handled
    assert result.break_loop
    assert result.error is None


def test_a_slash_prefixed_single_letter_alias_also_works():

    result = handle(build_handler(), "/q")

    assert result.handled
    assert result.break_loop


def test_a_message_that_looks_like_an_absolute_path_is_passed_to_the_agent():
    """Regression lock: any prompt whose first word started with
    "/" was treated as a command attempt, even an ordinary message
    that happens to reference a file path — a common shape of input
    for a coding assistant. It was swallowed as "Unknown command"
    and never reached the runner at all."""

    result = handle(
        build_handler(), "/home/user/project/file.py has a bug on line 12"
    )

    assert result.pass_to_agent
    assert not result.handled


def test_a_message_starting_with_a_short_path_is_still_passed_to_the_agent():

    result = handle(build_handler(), "/etc/hosts looks wrong")

    assert result.pass_to_agent
    assert not result.handled


def test_a_genuine_unknown_command_is_still_reported_as_such():
    """The path heuristic must not swallow real typo'd commands —
    only tokens shaped like a path (a second slash, or a dot right
    after the leading slash) should be treated as ordinary text."""

    result = handle(build_handler(), "/frobnicate")

    assert result.handled
    assert not result.pass_to_agent
    assert "Unknown command: /frobnicate" in result.message[0]
