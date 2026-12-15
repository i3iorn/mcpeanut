import difflib
import re
import shlex

from .intent_router import classify_intent
from .commands import CommandResult, COMMAND_REGISTRY, CommandInput
from peanut_tools import ToolRegistry
from peanut_providers import ProviderClient
from mcpeanut.feedback import FeedbackSink
from peanut_logging import get_logger
from mcpeanut.console.output import output
from ..coding_command import run_coding_command

_logger = get_logger("interactive_shell.command_handler")

# A real command token is a single word: "/quit", "/model", "/q".
# A leading slash alone is not enough to tell a command attempt
# apart from ordinary text that happens to start with one — most
# visibly an absolute file path ("/home/user/project/file.py has a
# bug"), which is common input for a coding assistant and was
# previously swallowed whole as an "Unknown command" instead of
# ever reaching the runner. Anything with a second slash or a dot
# right after the first token doesn't look like a command, so it
# falls through to the runner instead.
_COMMAND_TOKEN_RE = re.compile(r"^/[\w?][\w-]*$")


def _looks_like_a_command(token: str) -> bool:
    return bool(_COMMAND_TOKEN_RE.match(token))


class CommandHandler:
    def __init__(
        self,
        tools: ToolRegistry,
        columns: int,
        show_banner: bool,
        provider: ProviderClient,
        feedback_sink: FeedbackSink | None,
    ):
        self.tools = tools
        self.columns = columns
        self.show_banner = show_banner
        self.feedback_sink = feedback_sink
        self.provider = provider

    def refresh(
        self,
        *,
        tools: ToolRegistry | None = None,
        provider: ProviderClient | None = None,
    ) -> None:
        """Re-point the snapshotted provider/tools at live objects.

        The handler snapshots both at construction; model/provider
        switches and server reloads replace the runner's live
        objects, and without this refresh /model validation,
        /provider listing, /tools, and /clear keep consulting the
        startup snapshots. Called by AgentRunner.refresh_live_refs.
        """

        if tools is not None:
            self.tools = tools
        if provider is not None:
            self.provider = provider

    def _parse_shell_syntax(self, prompt: str) -> list[str] | None:
        try:
            return shlex.split(prompt)
        except ValueError as exc:
            _logger.info(
                "Prompt failed shell-syntax parsing; reporting as error.",
                extra={
                    "event": "command_handler_syntax_error",
                    "prompt": prompt,
                    "error": str(exc),
                },
            )
            return None

    def _is_command_token(self, token: str) -> bool:
        return bool(_COMMAND_TOKEN_RE.match(token))

    def _find_command(self, command_name: str):
        try:
            return next(
                (
                    command
                    for command in COMMAND_REGISTRY
                    if command.matches(command_name)
                ),
                None,
            )
        except AttributeError as exc:
            output.verbosity(1, str(exc))
            _logger.warning(
                "Unexpected AttributeError while matching command.",
                extra={
                    "event": "command_handler_match_error",
                    "prompt": "",
                    "first_token": command_name,
                    "error": str(exc),
                },
            )
            raise

    def _handle_intent(self, intent: str, prompt: str) -> CommandResult:
        """Handle a natural language intent by invoking the corresponding CLI subcommand."""
        if intent == "coding":
            # Treat the whole prompt as the request argument to the coding command.
            run_coding_command([prompt])
            return CommandResult(
                handled=True,
                message=["Coding task invoked."],
            )
        if intent == "eval":
            return CommandResult(
                handled=True,
                message=["Eval intent not supported via natural language."],
            )
        if intent == "config":
            return CommandResult(
                handled=True,
                message=["Config intent not supported via natural language."],
            )
        return CommandResult(handled=False, pass_to_agent=True)

    def handle(
        self,
        prompt: str,
        last_answer: str | None,
        context_length: int,
        max_output_tokens: int,
        turn_history: list[tuple[str, str]] | None = None,
        last_run_id: str = "",
        last_role: str = "",
        last_outcome: str = "",
        provider_name: str = "",
    ) -> CommandResult:

        _logger.debug(
            "Handling prompt.",
            extra={
                "event": "command_handler_prompt_received",
                "prompt": prompt,
            },
        )

        parts = self._parse_shell_syntax(prompt)
        if parts is None:
            return CommandResult(
                handled=True,
                error=ValueError("Invalid command syntax"),
                message=[f"Invalid command syntax: {prompt}"],
            )

        if not parts:
            _logger.debug(
                "Empty prompt after parsing; passing to runner.",
                extra={"event": "command_handler_empty_prompt"},
            )
            return CommandResult(
                handled=False,
                pass_to_agent=True,
            )

        # Natural language intent routing: if the prompt looks like a
        # known subcommand intent, invoke that subcommand directly.
        intent = classify_intent(prompt)
        if intent is not None:
            return self._handle_intent(intent, prompt)

        command_name = parts[0]

        # Doesn't look like a command attempt at all (no leading
        # slash, or a leading slash on something shaped like a
        # path/fraction rather than a single command word). Let
        # the runner handle it rather than risk hijacking an
        # ordinary message.
        if not self._is_command_token(command_name):

            _logger.debug(
                "First token does not look like a command; passing to runner.",
                extra={
                    "event": "command_handler_not_a_command",
                    "prompt": prompt,
                    "first_token": command_name,
                },
            )

            return CommandResult(
                handled=False,
                pass_to_agent=True,
            )

        cmd_spec = self._find_command(command_name)

        if cmd_spec is None:

            message = [f"Unknown command: {command_name}"]

            known_names = [
                name
                for command in COMMAND_REGISTRY
                for name in command.all_names()
            ]
            suggestions = difflib.get_close_matches(
                command_name, known_names, n=3
            )

            if suggestions:
                message.append("Did you mean: " + ", ".join(suggestions) + "?")

            _logger.info(
                "Unrecognized command.",
                extra={
                    "event": "command_handler_unknown_command",
                    "prompt": prompt,
                    "first_token": command_name,
                    "suggestions": suggestions,
                },
            )

            return CommandResult(
                handled=True,
                error=ValueError(message[0]),
                message=message,
            )

        args = parts[1:]

        output.verbosity(3, str(cmd_spec))

        _logger.debug(
            "Matched a command; parsing its parameters.",
            extra={
                "event": "command_handler_matched",
                "prompt": prompt,
                "command": cmd_spec.name,
                "command_args": args,
            },
        )

        try:
            parameters = cmd_spec.parse(args)
        except ValueError as exc:

            _logger.info(
                "Command parameter parsing failed.",
                extra={
                    "event": "command_handler_parse_error",
                    "command": cmd_spec.name,
                    "args": args,
                    "error": str(exc),
                },
            )

            return CommandResult(
                handled=True,
                error=exc,
                message=[
                    str(exc),
                    f"Usage: {cmd_spec.usage()}",
                ],
            )

        command_input = CommandInput(
            prompt=prompt,
            last_answer=last_answer,
            provider=self.provider,
            tools=self.tools,
            columns=self.columns,
            context_length=context_length,
            max_output_tokens=max_output_tokens,
            feedback_sink=self.feedback_sink,
            args=args,
            parameters=parameters,
            turn_history=turn_history,
            run_id=last_run_id,
            role=last_role,
            outcome=last_outcome,
            provider_name=provider_name,
        )

        _logger.info(
            "Dispatching command.",
            extra={
                "event": "command_handler_dispatch",
                "command": cmd_spec.name,
                "parameters": parameters,
            },
        )

        return cmd_spec.command(command_input)
