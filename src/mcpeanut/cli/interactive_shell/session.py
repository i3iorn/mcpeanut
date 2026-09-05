from .command_handler import CommandHandler
from .agent_runner import AgentRunner
from .commands import COMMAND_REGISTRY, CommandResult
from mcpeanut.presentation import output
from ...logging import get_logger

_logger = get_logger(__name__)


class InteractiveSession:
    def __init__(
        self,
        agent: AgentRunner,
        commands: CommandHandler,
        columns: int,
        show_banner: bool,
    ):
        self.agent = agent
        self.commands = commands
        self.columns = columns
        self.show_banner = show_banner
        self.last_answer: str | None = None

    def run(self) -> None:
        if self.show_banner:
            output.banner(
                model=self.agent.model,
                tools=self.agent.tools,
                width=self.columns,
                context_length=self.agent.context_length,
                max_output_tokens=self.agent.max_output_tokens,
                commands=sorted(c.name for c in COMMAND_REGISTRY),
            )

        while True:
            try:
                prompt = input(output.PROMPT).strip()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                continue

            if not prompt:
                continue

            try:
                result = self.commands.handle(
                    prompt,
                    self.last_answer,
                    context_length=self.agent.context_length,
                    max_output_tokens=self.agent.max_output_tokens,
                )

                _logger.info(*result.to_log())

                self._apply_state(result)
                self._render_message(result)

                if result.break_loop:
                    break

                if not result.pass_to_agent:
                    continue

            except Exception as exc:
                _logger.exception(
                    "Command handling failed.",
                    extra={
                        "event": "command_handling_failed",
                        "prompt": prompt,
                        "error": str(exc),
                    },
                )
                output.error(str(exc))
                continue

            try:
                self.last_answer = self.agent.run(prompt)

                output.response(str(self.last_answer), width=self.columns)

            except KeyboardInterrupt:
                output.error("Operation interrupted.")
            except Exception as exc:
                # Previously unlogged: the full traceback for every
                # agent-run failure in interactive mode was lost,
                # leaving only the short message shown to the user.
                _logger.exception(
                    "Agent run failed.",
                    extra={
                        "event": "interactive_agent_run_failed",
                        "prompt": prompt,
                        "error": str(exc),
                    },
                )
                output.error(str(exc))

    def _apply_state(self, result: CommandResult) -> None:
        """
        Act on state a command asked the session to apply on its
        behalf.

        A command function only receives a CommandInput — it has no
        reference to the AgentRunner it's running inside, so it has
        no way to act on the agent itself (e.g. switching models).
        `state` is how it asks the session to do that instead.
        """

        requested_model = result.state.get("model")

        if not requested_model:
            return

        try:
            self.agent.switch_model(requested_model)
            output.success(f"Switched to model: {requested_model}")

        except Exception as exc:
            _logger.warning(
                "Model switch failed.",
                extra={
                    "event": "model_switch_failed",
                    "requested_model": requested_model,
                    "error": str(exc),
                },
            )
            output.error(str(exc))

    def _render_message(self, result: CommandResult) -> None:
        """
        Show a command's message to the user.

        Several commands (/tools, /help, /clear) print their own
        output directly and return no message at all, so this is
        safe to call unconditionally. Commands that only set
        `message` (unknown command, invalid syntax, /feedback's
        outcome, ...) previously had it silently discarded here
        unless the command also happened to end the session.
        """

        if not result.message:
            if result.break_loop:
                output.success("Exiting interactive mode.")
            return

        if result.error is not None:
            status_type = output.error
        elif result.break_loop:
            status_type = output.success
        else:
            status_type = output.status

        for line in result.message:
            status_type(line)
