import difflib
import shlex

from mcpeanut.agent import ToolRegistry
from .commands import CommandResult, COMMAND_REGISTRY, CommandInput
from mcpeanut.feedback import FeedbackSink
from mcpeanut.presentation import output


class CommandHandler:
    def __init__(
        self,
        model: str,
        tools: ToolRegistry,
        columns: int,
        show_banner: bool,
        feedback_sink: FeedbackSink | None,
    ):
        self.model = model
        self.tools = tools
        self.columns = columns
        self.show_banner = show_banner
        self.feedback_sink = feedback_sink

    def handle(
        self,
        prompt: str,
        last_answer: str | None,
        context_length: int,
        max_output_tokens: int,
    ) -> CommandResult:

        try:
            parts = shlex.split(prompt)
        except ValueError as exc:
            return CommandResult(
                handled=True,
                error=exc,
                message=[f"Invalid command syntax: {exc}"],
            )

        if not parts:
            return CommandResult(
                handled=False,
                pass_to_agent=True,
            )

        command_name = parts[0]

        # Not a command. Let the agent handle it.
        if not command_name.startswith("/"):
            return CommandResult(
                handled=False,
                pass_to_agent=True,
            )

        try:
            cmd_spec = next(
                (
                    command
                    for command in COMMAND_REGISTRY
                    if command.matches(command_name)
                ),
                None,
            )
        except AttributeError as exc:
            output.verbosity(1, str(exc))
            raise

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

            return CommandResult(
                handled=True,
                error=ValueError(message[0]),
                message=message,
            )

        args = parts[1:]

        output.verbosity(3, str(cmd_spec))

        try:
            parameters = cmd_spec.parse(args)
        except ValueError as exc:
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
            model=self.model,
            tools=self.tools,
            columns=self.columns,
            context_length=context_length,
            max_output_tokens=max_output_tokens,
            feedback_sink=self.feedback_sink,
            args=args,
            parameters=parameters,
        )

        return cmd_spec.command(command_input)
