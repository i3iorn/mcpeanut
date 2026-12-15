from collections.abc import Callable
import inspect
import time

from .status_bar import RunStats, collect_snapshot, format_status_line

from .command_handler import CommandHandler
from .agent_runner import AgentRunner
from .commands import COMMAND_REGISTRY, CommandResult
from .ntfy import NtfyIO, NtfyStopWatcher, STOP_TOKEN
from .stop_control import KeyStopWatcher
from mcpeanut.console.output import output
from mcpeanut.config import set_user_setting
from peanut_core.stop import StopRequest, StopRequested
from peanut_logging import get_logger
from peanut_providers import ModelSettings, create_provider

_logger = get_logger(__name__)


def _provider_models(provider) -> list[str]:
    """Model names a provider reports, tolerating both the property
    and method styles (and providers that report none)."""

    try:
        models = provider.models
        if callable(models):
            return list(models())
        return list(models)
    except Exception:  # pragma: no cover - defensive
        return []


def _provider_name(provider) -> str | None:
    """Display name for a provider client, or None if unknown."""

    if provider is None:
        return None
    name = getattr(provider, "provider_name", None)
    if isinstance(name, str) and name:
        return name
    return type(provider).__name__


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
        show_status_bar: bool = True,
    ):
        self.runner = agent
        self.commands = commands
        self.columns = columns
        self.show_banner = show_banner
        self.stop_key = stop_key
        self.show_status_bar = show_status_bar
        self.last_answer: str | None = None
        self._turns = 0
        self._last_run: RunStats | None = None
        self._started_at: float | None = None

        # `prompt_source` only needs a next_prompt() -> str | None
        # method — TerminalPromptSource by default, or e.g. NtfyIO
        # to read prompts from an ntfy.sh topic instead of stdin.
        self.prompt_source = prompt_source or TerminalPromptSource()

        # When set, every answer and error is also handed to this
        # (e.g. NtfyIO.publish) so a caller with no terminal of
        # their own — an ntfy topic on a phone — still gets fed
        # back the result, not just whatever's printed to stderr.
        self.response_sink = response_sink

        # Handle handler implementations (including test doubles) that
        # predate the optional run-provenance kwargs.
        try:
            handle = getattr(commands, "handle", None)
            self._handler_accepts_run_meta = bool(
                callable(handle)
                and "last_run_id"
                in inspect.signature(handle).parameters
            )
        except (TypeError, ValueError, AttributeError):  # pragma: no cover
            self._handler_accepts_run_meta = False

    def run(self) -> None:
        self._started_at = time.monotonic()
        if self.show_banner:
            output.banner(
                model=self.runner.agent.get_model_name(),
                tools=self.runner.agent.get_registered_tools(),
                width=self.columns,
                provider=_provider_name(
                    getattr(self.runner.agent, "provider", None)
                ),
                context_length=self.runner.context_length,
                max_output_tokens=self.runner.max_output_tokens,
                commands=sorted(c.name for c in COMMAND_REGISTRY),
            )

        while True:
            self._render_status_bar()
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

                handle_kwargs = {
                    "context_length": self.runner.context_length,
                    "max_output_tokens": self.runner.max_output_tokens,
                    "turn_history": self.runner._turn_history,
                }
                if self._handler_accepts_run_meta:
                    handle_kwargs.update(
                        {
                            "last_run_id": getattr(self.runner, "last_run_id", ""),
                            "last_role": getattr(self.runner, "last_role", ""),
                            "last_outcome": getattr(
                                self.runner, "last_outcome", ""
                            ),
                            "provider_name": _provider_name(
                                getattr(self.runner.agent, "provider", None)
                            )
                            or "",
                        }
                    )
                result = self.commands.handle(
                    prompt,
                    self.last_answer,
                    **handle_kwargs,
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
                        run_started = time.perf_counter()
                        self.last_answer = self.runner.run(
                            prompt,
                            stop=stop,
                            use_orchestrator=result.pass_to_agent,
                        )
                        self._last_run = RunStats(
                            duration_s=time.perf_counter() - run_started,
                            output_chars=len(str(self.last_answer)),
                        )
                        self._turns += 1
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

    def _render_status_bar(self) -> None:
        """Print the status line above the next prompt.

        Terminal-only by design: an ntfy-driven session has no
        screen (and its user is on a phone), and a piped stdin
        would only collect escape-free junk via stderr. Best-effort
        — a broken snapshot must never break the prompt loop.
        """

        if not self.show_status_bar:
            return
        if not isinstance(self.prompt_source, TerminalPromptSource):
            return
        if not output.is_tty:
            return
        try:
            elapsed = (
                time.monotonic() - self._started_at
                if self._started_at is not None
                else 0.0
            )
            snapshot = collect_snapshot(
                self.runner,
                context_length=self.runner.context_length,
                turns=self._turns,
                elapsed_s=elapsed,
                last_run=self._last_run,
            )
            output.status_bar(format_status_line(snapshot, self.columns))
        except Exception:  # pragma: no cover - defensive
            _logger.debug(
                "Status bar rendering failed.",
                extra={"event": "status_bar_render_failed"},
            )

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

        if result.state.provider is not None:
            self._apply_provider_switch(
                result.state.provider,
                result.state.provider_model,
                result.state.persist,
            )

        elif requested_model is not None:
            new_agent = self.runner.agent.with_new_model(requested_model)
            switched = False
            try:
                self.runner.switch_agent(new_agent)
                switched = True
                self.runner.refresh_live_refs(self.commands)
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

            if switched and result.state.persist:
                self._persist_model(requested_model)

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
                self.runner.refresh_live_refs(self.commands)
                message = "Reloaded server configuration."
                if failures:
                    message += (
                        f" ({len(failures)} of {len(server_configs)} "
                        "server(s) failed to start; their tools are "
                        "unavailable.)"
                    )
                output.success(message)

    def _persist_model(self, model: str) -> None:
        """Save a model as the persistent default (opt-in via --save).

        A failure here does not undo the in-session switch that
        already succeeded; it is reported so the user knows the
        choice only lasts for this session.
        """

        try:
            set_user_setting("llm.model", model)
        except Exception as exc:
            _logger.warning(
                "Persisting model failed.",
                extra={
                    "event": "model_persist_failed",
                    "model": model,
                    "error": str(exc),
                },
            )
            output.error(f"Switched, but saving the model failed: {exc}")
        else:
            output.success("Saved model as your default.")

    def _apply_provider_switch(
        self,
        provider_name: str,
        requested_model: str | None,
        persist: bool,
    ) -> None:
        """Switch the runner to another provider (``/provider``).

        The new client is built from the current provider's settings
        so context/output limits and retry policy carry over. An
        explicitly requested model is validated against the new
        provider's reported models and the switch aborted — keeping
        the old provider — when it isn't one of them; with no model
        requested, the current model is kept when the new provider
        offers it (or reports nothing), falling back to its first
        reported model otherwise.
        """

        current_provider = self.runner.agent.provider
        current_model = current_provider.model
        current_config = current_provider.config

        def settings_for(model: str) -> ModelSettings:
            return ModelSettings(
                model=model,
                context_length=current_config.context_length,
                max_output_tokens=current_config.max_output_tokens,
                request_timeout=current_config.request_timeout,
                temperature=current_config.temperature,
                retry_max_attempts=current_config.retry_max_attempts,
                retry_base_delay=current_config.retry_base_delay,
                base_url=current_config.base_url,
            )

        try:
            new_provider = create_provider(
                provider_name,
                settings_for(requested_model or current_model),
            )
            available = _provider_models(new_provider)

            if requested_model:
                if available and requested_model not in available:
                    output.error(
                        f"Unknown model {requested_model!r} for provider "
                        f"{provider_name}. Available: {', '.join(available)}"
                    )
                    return
                final_model = requested_model
            elif available and current_model not in available:
                final_model = available[0]
                new_provider = create_provider(
                    provider_name, settings_for(final_model)
                )
            else:
                final_model = current_model

            new_agent = self.runner.agent.with_new_provider(new_provider)
            self.runner.switch_agent(new_agent)
            self.runner.refresh_live_refs(self.commands)

        except Exception as exc:
            _logger.warning(
                "Provider switch failed.",
                extra={
                    "event": "provider_switch_failed",
                    "requested_provider": provider_name,
                    "requested_model": requested_model,
                    "error": str(exc),
                },
            )
            output.error(str(exc))
            return

        output.success(
            f"Switched to provider: {provider_name} (model: {final_model})"
        )

        if persist:
            try:
                set_user_setting("llm.provider", provider_name)
                set_user_setting("llm.model", final_model)
            except Exception as exc:
                _logger.warning(
                    "Persisting provider/model failed.",
                    extra={
                        "event": "provider_persist_failed",
                        "provider": provider_name,
                        "model": final_model,
                        "error": str(exc),
                    },
                )
                output.error(
                    f"Switched, but saving the provider/model failed: {exc}"
                )
            else:
                output.success("Saved provider and model as your defaults.")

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
