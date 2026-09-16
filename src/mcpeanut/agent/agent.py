from __future__ import annotations

from mcpeanut.logging import get_logger
from mcpeanut.output import output
from mcpeanut.runtime_context import runtime_context
from mcpeanut.stop import StopRequest, StopRequested

from mcpeanut.tools import ToolExecutor
from mcpeanut.providers import ProviderMessage, ProviderClient
from .config import AgentConfig
from .loop import AgentLoop
from .conversation import Conversation
from .tool_runner import ToolRunner

_logger = get_logger("agent")


class Agent:
    """MCPeanut runner.

    Coordinates the language model, conversation state,
    tool registry, tool execution, and runner loop.
    """

    def __init__(
        self,
        provider: ProviderClient,
        executor: ToolExecutor,
        config: AgentConfig | None = None,
        loop_class: type | None = None,
    ) -> None:

        self.provider = provider
        self.config = config or AgentConfig()
        self.executor = executor
        self._loop_class = loop_class or AgentLoop

        self.conversation = Conversation()

        self.tool_runner = ToolRunner(self.executor)

        _logger.debug(
            "Agent initialized.",
            extra={
                "event": "agent_initialized",
                "model": provider.model,
                "tool_count": len(self.get_registered_tools()),
                "max_iterations": self.config.max_iterations,
            },
        )

    # ========================================================
    # Public API
    # ========================================================

    def with_new_model(self, requested_model: str) -> Agent:
        from dataclasses import replace
        from mcpeanut.providers.settings import ModelSettings

        # Preserve all current provider settings but change the model.
        updated_config = replace(
            self.provider.config,
            model=requested_model,
        )
        # Rebuild the same adapter class with the new settings.
        new_provider = self.provider.__class__(updated_config)
        return Agent(
            new_provider,
            config=self.config,
            executor=self.executor,
            loop_class=self._loop_class,
        )

    def get_model_name(self) -> str:
        """Return the configured model name."""
        return self.provider.model

    def get_registered_tools(self) -> tuple:
        """Return the registered tool definitions."""
        return self.executor.registry.definitions

    def get_tool_registry(self):
        """Return the tool registry instance."""
        return self.executor.registry

    def update_registry(self, registry) -> None:
        """Replace the tool registry (e.g. after server reload)."""
        self.executor.registry = registry

    def run(
        self,
        prompt: str,
        *,
        stop: StopRequest | None = None,
    ) -> str:
        """Run the runner against a user prompt.

        `stop`, when given, is checked at the top of every loop
        iteration; a requested stop raises StopRequested there
        instead of making another model call.
        """

        _logger.info(
            "Agent run started.",
            extra={
                "event": "agent_run_started",
                "prompt": prompt,
            },
        )

        # The executor's "don't repeat a known failure" guard is
        # meant to stop one run from looping on the same bad call,
        # not to permanently blacklist it — but self.executor is
        # built once in __init__ and outlives every run() call in
        # an interactive session. Without this, a transient failure
        # (a network blip, a momentarily unavailable server) in one
        # turn would silently and permanently refuse a legitimate
        # retry of the exact same call in any later, unrelated turn.
        self.executor.reset_failure_memory()

        # Refreshed every run rather than once at construction: an
        # interactive session can live for hours, and add_context()
        # replacing the previous value on a repeat key keeps this
        # from piling up one stale date per turn.
        self.conversation.add_context(runtime_context())
        self.conversation.add_user(prompt)

        output.verbosity(
            1,
            f"Starting runner loop (max_iterations={self.config.max_iterations})."
        )

        with output.spinner("MCPeanut is working") as spinner:
            if stop is not None:
                # Instant feedback: flip the spinner to "Stopping..."
                # and abort the in-flight provider call the moment a
                # stop is requested (watcher thread), not at the next
                # checkpoint (workflow thread).
                stop.add_on_stop(
                    lambda: spinner.update("Stopping current request")
                )

                abort = getattr(self.provider, "abort_request", None)
                if abort is not None:
                    stop.add_on_stop(abort)

            try:
                # Delegate loop execution to AgentLoop (SRP separation).
                loop = self._loop_class(self) if self._loop_class else AgentLoop(self)
                result = loop.run(stop=stop)

                # Distinguish a real answer from the iteration-limit
                # message so the event log doesn't treat exhaustion
                # as a successful run.
                is_limit = result == self._iteration_limit_message()

                _logger.info(
                    "Agent run completed." if not is_limit else "Agent run completed (limit reached).",
                    extra={
                        "event": "agent_run_completed" if not is_limit else "agent_run_limit_reached",
                        "success": not is_limit,
                        "result_preview": result[:200],
                    },
                )

                return result

            except StopRequested:

                _logger.info(
                    "Agent run cancelled by the user.",
                    extra={
                        "event": "agent_run_cancelled",
                        "model": self.get_model_name(),
                        "prompt_preview": prompt[:200],
                    },
                )

                raise

            except Exception as exc:

                _logger.exception(
                    "Agent run failed (model=%s): %s",
                    self.get_model_name(),
                    exc,
                    extra={
                        "event": "agent_run_failed",
                        "model": self.get_model_name(),
                        "error": str(exc),
                        "prompt_preview": prompt[:200],
                    },
                )

                raise

    # ========================================================
    # Agent loop
    # ========================================================

    def _run_loop(
        self,
        stop: StopRequest | None = None,
    ) -> str:
        """Run the model/tool loop."""

        for iteration in range(self.config.max_iterations):

            if stop is not None:
                stop.raise_if_requested()

            _logger.debug(
                "Agent iteration started.",
                extra={
                    "event": "agent_iteration_started",
                    "iteration": iteration + 1,
                    "max_iterations": self.config.max_iterations,
                },
            )

            response = self._ask_model()

            # Store the reply whole, tool calls included: the model
            # needs to see what it asked for alongside the results
            # that answer it.
            #
            # A reply with neither text nor tool calls carries no
            # information, so there is nothing to record; the
            # empty-response handling below deals with it.
            if not (response.is_empty and not response.has_tool_calls):

                self.conversation.add_message(
                    response.to_conversation_message()
                )

                _logger.debug(
                    "Assistant message added.",
                    extra={
                        "event": "assistant_message_added",
                        "iteration": iteration + 1,
                        "message_count": len(self.conversation.messages),
                    },
                )

            # ------------------------------------------------
            # Tool calls
            # ------------------------------------------------

            if response.has_tool_calls:

                _logger.info(
                    "Model requested tool calls.",
                    extra={
                        "event": "agent_tool_calls_requested",
                        "iteration": iteration + 1,
                        "tool_call_count": len(response.tool_calls),
                        "tool_names": [tc.name for tc in response.tool_calls],
                    },
                )

                self.tool_runner.run_tool_calls(
                    response, self.conversation
                )
                continue

            # ------------------------------------------------
            # Final response
            # ------------------------------------------------

            if not response.is_empty:

                _logger.info(
                    "Final response received.",
                    extra={
                        "event": "agent_final_response",
                        "iteration": iteration + 1,
                        "content_preview": response.content[:200],
                    },
                )

                return response.content.strip()

            # ------------------------------------------------
            # Empty response
            # ------------------------------------------------

            if self._is_last_iteration(iteration):

                _logger.warning(
                    "Model returned empty response on last iteration.",
                    extra={
                        "event": "agent_empty_last_iteration",
                        "iteration": iteration + 1,
                    },
                )

                return self._empty_response_message()

            _logger.debug(
                "Model returned empty response; retrying.",
                extra={
                    "event": "agent_empty_retry",
                    "iteration": iteration + 1,
                },
            )

            self._request_response()

        _logger.error(
            "Iteration limit reached.",
            extra={
                "event": "agent_iteration_limit",
                "max_iterations": self.config.max_iterations,
            },
        )

        return self._iteration_limit_message()

    # ========================================================
    # Model
    # ========================================================

    def _log_model_request(self) -> None:
        """Log model request details."""
        output.verbosity(2,
            f"Sending {len(self.conversation.messages)} message(s) "
            f"to '{self.get_model_name()}'."
        )
        last_msg = self.conversation.messages[-1] if self.conversation.messages else "(none)"
        output.verbosity(3,
            f"Last message: "
            f"{last_msg}"
        )
        output.verbosity(3,
            f"Offering {len(self.get_registered_tools())} tool schema(s)."
        )
        _logger.debug(
            "Sending messages to model.",
            extra={
                "event": "agent_model_request",
                "message_count": len(self.conversation.messages),
                "model": self.get_model_name(),
                "tool_schema_count": len(self.get_registered_tools()),
            },
        )

    def _log_model_reply(self, response: ProviderMessage) -> None:
        """Log model reply details."""
        _logger.debug(
            "Model replied.",
            extra={
                "event": "agent_model_reply",
                "has_tool_calls": response.has_tool_calls,
                "content_length": len(response.content),
                "tool_calls": [tc.name for tc in response.tool_calls],
            },
        )
        output.verbosity(2,
            f"Model replied with "
            f"{'a tool call' if response.has_tool_calls else 'text'} "
            f"({len(response.content)} char(s) of content)."
        )
        output.verbosity(3,
            f"Response content: {response.content}"
        )
        output.verbosity(3,
            f"Response tool_calls: "
            f"{[tc.name for tc in response.tool_calls]}"
        )

    def _ask_model(self) -> ProviderMessage:
        """Ask Provider for the next runner response."""
        self._log_model_request()
        response = self.provider.chat(
            messages=self.conversation.messages,
            tools=self.get_registered_tools(),
            system=self.conversation.system_prompt,
        )
        self._log_model_reply(response)
        return response

    # ========================================================
    # Empty responses
    # ========================================================

    def _request_response(self) -> None:
        """Ask the model to provide a usable response."""

        self.conversation.add_user(
            "Please provide a response to the user's request."
        )

    def _empty_response_message(self) -> str:
        """Return the empty-response error."""

        return (
            "MCPeanut did not receive a usable "
            "response from the model."
        )

    # ========================================================
    # Iteration
    # ========================================================

    def _is_last_iteration(
        self,
        iteration: int,
    ) -> bool:

        return (
            iteration
            >= self.config.max_iterations - 1
        )

    def _iteration_limit_message(self) -> str:
        """Return the iteration-limit response."""

        return (
            "MCPeanut reached its maximum number of "
            f"runner iterations "
            f"({self.config.max_iterations}) "
            "before finishing the request."
        )