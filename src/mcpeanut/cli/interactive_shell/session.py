from collections.abc import Callable

from .command_handler import CommandHandler
from .agent_runner import AgentRunner
from .commands import COMMAND_REGISTRY, CommandResult
from .ntfy import NtfyIO, NtfyStopWatcher, STOP_TOKEN
from .stop_control import KeyStopWatcher
from mcpeanut.output import output
from peanut_core.stop import StopRequest, StopRequested
from peanut_logging import get_logger

_logger = get_logger(__name__)


class TerminalPromptSource:
    """Reads prompts from stdin — the default, interactive-terminal
    behavior."""

    def next_prompt(self) -> str | None:
        """Return the next line of input, or None at end of input.

        A Ctrl-C is reported and swallowed rather than ending the
        session: it returns "" (an empty prompt InteractiveSession
        already knows to skip) so one interrupted line doesn't take
        down the whole shell.

        An Escape anywhere in a typed line means "clear the prompt
        and start fresh": the composing text is discarded and the
        session re-prompts. At an empty prompt a bare Escape is
        therefore a harmless no-op, which is exactly the point — the
        key is never interpreted as content.
        """

        try:
            line = input(output.PROMPT)
        except EOFError:
            output.terminal.write()
            return None
        except KeyboardInterrupt:
            output.terminal.write()
            return ""

        if "\x1b" in line:
            return ""

        return line


class InteractiveSession:
    def __init__(
        self,
        agent: AgentRunner,
        commands: CommandHandler,
        columns: int,
        show_banner: bool,
        prompt_source: object | None = None,
        response_sink: Callable[[str], None] | None = None,
        stop_key: str = "escape",
    ):
        self.runner = agent
        self.commands = commands
        self.columns = columns
        self.show_banner = show_banner
        self.stop_key = stop_key
        self.last_answer: str | None = None

        # `prompt_source` only needs a next_prompt() -> str | None
        # method — TerminalPromptSource by default, or e.g. NtfyIO
        # to read prompts from an ntfy.sh topic instead of stdin.
        self.prompt_source = prompt_source or TerminalPromptSource()

        # When set, every answer and error is also handed to this
        # (e.g. NtfyIO.publish) so a caller with no terminal of
        # their own — an ntfy topic on a phone — still gets fed
        # back the result, not just whatever's printed to stderr.
        self.response_sink = response_sink

    def run(self) -> None:
        if self.show_banner:
            output.banner(
                model=self.runner.agent.get_model_name(),
                tools=self.runner.agent.get_registered_tools(),
                width=self.columns,
                context_length=self.runner.context_length,
                max_output_tokens=self.runner.max_output_tokens,
                commands=sorted(c.name for c in COMMAND_REGISTRY),
            )

        while True:
            prompt = self.prompt_source.next_prompt()

            if prompt is None:
                break

            prompt = prompt.strip()

            if not prompt:
                continue

            if prompt == STOP_TOKEN:
                # A remote stop instruction (e.g. an ntfy push): if a
                # run is active, its NtfyStopWatcher has already
                # cancelled it. This swallows the leftover token so it
                # is never fed to the agent, and acknowledges it.
                output.status("Stopped the current request.")
                self._publish("Stopped the current request.")
                continue

            try:
                _logger.debug(
                    "Passing prompt to command handler.",
                    extra={
                        "event": "session_command_handler_call",
                        "prompt": prompt,
                    },
                )

                result = self.commands.handle(
                    prompt,
                    self.last_answer,
                    context_length=self.runner.context_length,
                    max_output_tokens=self.runner.max_output_tokens,
                    turn_history=self.runner._turn_history,
                )

                class_name, payload = result.to_log()
                _logger.info(class_name, **payload)

                _logger.debug(
                    "Command handler classified the prompt.",
                    extra={
                        "event": "session_command_handler_result",
                        "prompt": prompt,
                        "handled": result.handled,
                        "pass_to_agent": result.pass_to_agent,
                        "break_loop": result.break_loop,
                    },
                )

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
                self._publish(f"Error: {exc}")
                continue

            try:
                # A fresh stop flag per turn, watched only for the
                # duration of the run: pressing the stop key asks the
                # workflow to unwind at its next checkpoint, then we
                # fall back through to the prompt. When the prompt
                # source is an ntfy stream (no local keyboard), a
                # separate watcher on its own connection cancels the
                # run when a "!stop" push arrives.
                stop = StopRequest()

                remote_watcher = (
                    NtfyStopWatcher(self.prompt_source, stop)
                    if isinstance(self.prompt_source, NtfyIO)
                    else None
                )

                with KeyStopWatcher(stop, self.stop_key):
                    if remote_watcher is not None:
                        remote_watcher.start()

                    try:
                        self.last_answer = self.runner.run(
                            prompt,
                            stop=stop,
                            use_orchestrator=result.pass_to_agent,
                        )
                    finally:
                        if remote_watcher is not None:
                            remote_watcher.stop()

                output.response(str(self.last_answer), width=self.columns)
                self._publish(str(self.last_answer))

            except StopRequested as exc:

                _logger.info(
                    "Interactive run cancelled by the user.",
                    extra={
                        "event": "interactive_run_cancelled",
                        "prompt": prompt,
                    },
                )

                output.error("Stopped the current request.")
                self._publish("Stopped the current request.")

                # An orchestrated run reports the steps it had already
                # completed; show them so that partial work isn't lost.
                if exc.partial_answer:
                    output.response(exc.partial_answer, width=self.columns)
                    self._publish(exc.partial_answer)

            except KeyboardInterrupt:
                output.error("Operation interrupted.")
            except Exception as exc:
                # Previously unlogged: the full traceback for every
                # runner-run failure in interactive mode was lost,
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
                self._publish(f"Error: {exc}")

    def _publish(self, text: str) -> None:
        """Hand a result to response_sink, if one was given.

        Best-effort by design: NtfyIO.publish() (the current only
        implementation) already swallows and logs its own failures,
        so there is nothing more useful to do with an exception here
        than let it surface like any other bug.
        """

        if self.response_sink is not None:
            self.response_sink(text)

    def _apply_state(self, result: CommandResult) -> None:
        """
        Act on state a command asked the session to apply on its
        behalf.

        A command function only receives a CommandInput — it has no
        reference to the AgentRunner it's running inside, so it has
        no way to act on the runner itself (e.g. switching models).
        `state` is how it asks the session to do that instead.
        """

        requested_model = result.state.model

        if requested_model is not None:
            new_agent = self.runner.agent.with_new_model(requested_model)
            try:
                self.runner.switch_agent(new_agent)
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

        server_configs = result.state.server_configs

        if server_configs is not None:
            try:
                failures = self.runner.reload_servers(server_configs)
            except Exception as exc:
                _logger.warning(
                    "Server reload failed.",
                    extra={
                        "event": "server_reload_failed",
                        "server_count": len(server_configs),
                        "error": str(exc),
                    },
                )
                output.error(str(exc))
            else:
                if failures:
                    for name, error in failures:
                        output.error(f"Server '{name}' failed to reload: {error}")
                output.success("Reloaded server configuration.")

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
                self._publish("Exiting interactive mode.")
            return

        if result.error is not None:
            status_type = output.error
        elif result.break_loop:
            status_type = output.success
        else:
            status_type = output.status

        for line in result.message:
            status_type(line)

        # A response_sink is the only feedback channel for a caller
        # with no terminal of their own (e.g. an ntfy topic), so a
        # command's own message needs the same treatment an agent
        # answer gets — otherwise something like an unrecognized
        # command or a /feedback confirmation would be printed here
        # and never reach them at all.
        self._publish("\n".join(result.message))
