from __future__ import annotations

from peanut_logging import get_logger
from mcpeanut.console.output import output
from peanut_core.runtime_context import runtime_context
from peanut_core.stop import StopRequest, StopRequested

from peanut_tools import ToolExecutor
from peanut_providers import ProviderMessage, ProviderClient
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

        updated_config = replace(
            self.provider.config,
            model=requested_model,
        )
        new_provider = self.provider.__class__(updated_config)
        return Agent(
            new_provider,
            config=self.config,
            executor=self.executor,
            loop_class=self._loop_class,
        )

    def with_new_provider(self, provider_client: ProviderClient) -> Agent:
        """Return a copy of this agent talking to a different provider client.

        The caller builds the client (``create_provider`` with the
        current provider's settings, adjusted as needed); this only
        carries over the executor, config, and runner-loop class so
        the conversation can be preserved by the caller exactly as
        with :meth:`with_new_model`.
        """

        return Agent(
            provider_client,
            config=self.config,
            executor=self.executor,
            loop_class=self._loop_class,
        )

    def get_provider_name(self) -> str:
        """Return the name of the provider serving this agent."""

        name = getattr(self.provider, "provider_name", None)
        if isinstance(name, str) and name:
            return name
        return type(self.provider).__name__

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

        self.executor.reset_failure_memory()
        self.conversation.add_context(runtime_context())
        self.conversation.add_user(prompt)

        output.verbosity(
            1,
            f"Starting runner loop (max_iterations={self.config.max_iterations})."
        )

        with output.spinner("MCPeanut is working") as spinner:
            if stop is not None:
                stop.add_on_stop(
                    lambda: spinner.update("Stopping current request")
                )

                abort = getattr(self.provider, "abort_request", None)
                if abort is not None:
                    stop.add_on_stop(abort)

            try:
                loop = self._loop_class(self) if self._loop_class else AgentLoop(self)
                result = loop.run(stop=stop, spinner=spinner)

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
    # Model
    # ========================================================

    def _log_model_request(self) -> None:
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

    def _ask_model(self, spinner: object | None = None) -> ProviderMessage:
        self._log_model_request()
        response = self.provider.chat(
            messages=self.conversation.messages,
            tools=self.get_registered_tools(),
            system=self.conversation.system_prompt,
        )
        self._log_model_reply(response)
        return response

    def _iteration_limit_message(self) -> str:

        return (
            "MCPeanut reached its maximum number of "
            f"runner iterations "
            f"({self.config.max_iterations}) "
            "before finishing the request."
        )
