from __future__ import annotations

from mcpeanut.logging import get_logger
from mcpeanut.presentation import output
from mcpeanut.presentation.spinner import Spinner
from .tools import ToolExecutor
from .providers import ProviderMessage, ProviderClient
from .config import AgentConfig
from .conversation import Conversation
from .tool_runner import ToolRunner
from functools import lru_cache
import json

from .runtime_context import runtime_context

_logger = get_logger("runner-runner")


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
    ) -> None:

        self.provider = provider
        self.config = config or AgentConfig()
        self.executor = executor

        self.conversation = Conversation()

        self.tool_runner = ToolRunner(self.executor)

        # Cache identical chat prompts to avoid redundant LLM calls.
        original_chat = self.provider.chat

        @lru_cache(maxsize=32)
        def _cached_chat(
            messages_json: str,
            tools_json: str,
            system_json: str | None,
        ) -> ProviderMessage:
            return original_chat(
                messages=json.loads(messages_json),
                tools=json.loads(tools_json),
                system=system_json,
            )

        def chat_wrapper(
            messages, tools=(), system=None
        ) -> ProviderMessage:
            return _cached_chat(
                json.dumps(messages, sort_keys=True),
                json.dumps(tools, sort_keys=True),
                system,
            )

        self.provider.chat = chat_wrapper

        _logger.debug(
            "Agent initialized.",
            extra={
                "event": "agent_initialized",
                "model": provider.model,
                "tool_count": len(self.executor.registry.tools),
                "max_iterations": self.config.max_iterations,
            },
        )

    # ========================================================
    # Public API
    # ========================================================

    def with_new_model(self, requested_model: str) -> Agent:
        new_provider_class = self.provider.__class__
        new_provider = new_provider_class(
            config=self.provider.config
        )
        return Agent(
            new_provider,
            config=self.config,
            executor=self.executor,
        )

    def run(
        self,
        prompt: str,
    ) -> str:
        """Run the runner against a user prompt."""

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

        spinner = None

        # Read off `output` rather than the frozen config constant,
        # so --silent can actually turn the spinner off.
        if output.show_spinner:
            spinner = Spinner("MCPeanut is working")
            spinner.start()

        try:
            result = self._run_loop()

            _logger.info(
                "Agent run completed.",
                extra={
                    "event": "agent_run_completed",
                    "success": True,
                    "result_preview": result[:200],
                },
            )

            return result

        except Exception as exc:

            _logger.exception(
                "Agent run failed with unexpected exception.",
                extra={
                    "event": "agent_run_failed",
                    "error": str(exc),
                },
            )

            raise

        finally:
            if spinner is not None:
                spinner.stop()

    # ========================================================
    # Agent loop
    # ========================================================

    def _run_loop(self) -> str:
        """Run the model/tool loop."""

        for iteration in range(self.config.max_iterations):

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

    def _ask_model(self) -> ProviderMessage:
        """Ask Provider for the next runner response."""

        output.verbosity(2,
            f"Sending {len(self.conversation.messages)} message(s) "
            f"to '{self.provider.model}'."
        )
        output.verbosity(3,
            f"Last message: "
            f"{self.conversation.messages[-1]}"
        )
        output.verbosity(3,
            f"Offering {len(self.executor.registry.tools)} tool schema(s)."
        )

        _logger.debug(
            "Sending messages to model.",
            extra={
                "event": "agent_model_request",
                "message_count": len(self.conversation.messages),
                "model": self.provider.model,
                "tool_schema_count": len(self.executor.registry.tools),
            },
        )

        response = self.provider.chat(
            messages=self.conversation.messages,
            tools=tuple(v for k, v in self.executor.registry.tools.items()),
            system=self.conversation.system_prompt,
        )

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

        return response

    # ========================================================
    # Tool execution
    # ========================================================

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
