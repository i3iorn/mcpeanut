from .command_handler import CommandHandler
from .agent_runner import AgentRunner
from .commands import COMMAND_REGISTRY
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

                if result.break_loop:
                    status_type = output.success if result.handled else output.error
                    status_type(result.message[0] if result.message else "Exiting interactive mode.")
                    break

                if not result.pass_to_agent:
                    continue

            except Exception as exc:
                _logger.exception(exc, exc_info=True)
                output.error(str(exc))
                continue

            try:
                self.last_answer = self.agent.run(prompt)

                output.response(str(self.last_answer), width=self.columns)

            except KeyboardInterrupt:
                output.error("Operation interrupted.")
            except Exception as exc:
                output.error(str(exc))
