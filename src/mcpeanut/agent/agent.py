from __future__ import annotations

import datetime

from mcpeanut.mcp_client import MCPToolResult
from mcpeanut.logging import get_logger
from mcpeanut.mcp_client import MCPToolCaller
from mcpeanut.presentation import output
from mcpeanut.presentation.spinner import Spinner
from .tools import ToolCall, ToolRegistry, ToolExecutor
from .tools.serialize import serialize_mcp_tool_result
from .protocols import ProviderMessage, ProviderClient
from .config import AgentConfig
from .conversation import Conversation

_logger = get_logger("agent-runner")


class Agent:
    """MCPeanut agent.

    Coordinates the language model, conversation state,
    tool registry, tool execution, and agent loop.
    """

    def __init__(
        self,
        provider: ProviderClient,
        tools: ToolRegistry,
        mcp: MCPToolCaller,
        config: AgentConfig | None = None,
    ) -> None:

        self.provider = provider
        self.tools = tools
        self.config = config or AgentConfig()

        self.conversation = Conversation()

        self.executor = ToolExecutor(
            mcp=mcp,
            registry=tools,
        )

        _logger.debug(
            "Agent initialized.",
            extra={
                "event": "agent_initialized",
                "model": provider.model,
                "tool_count": len(tools),
                "max_iterations": self.config.max_iterations,
            },
        )

    # ========================================================
    # Public API
    # ========================================================

    def run(
        self,
        prompt: str,
    ) -> str:
        """Run the agent against a user prompt."""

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
        self.conversation.add_context(
            {"current_date": datetime.date.today().isoformat()}
        )
        self.conversation.add_user(prompt)

        output.verbosity(
            1,
            f"Starting agent loop (max_iterations={self.config.max_iterations})."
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

                self._execute_tools(response)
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
        """Ask Provider for the next agent response."""

        output.verbosity(2,
            f"Sending {len(self.conversation.messages)} message(s) "
            f"to '{self.provider.model}'."
        )
        output.verbosity(3,
            f"Last message: "
            f"{self.conversation.messages[-1]}"
        )
        output.verbosity(3,
            f"Offering {len(self.tools)} tool schema(s)."
        )

        _logger.debug(
            "Sending messages to model.",
            extra={
                "event": "agent_model_request",
                "message_count": len(self.conversation.messages),
                "model": self.provider.model,
                "tool_schema_count": len(self.tools),
            },
        )

        response = self.provider.chat(
            messages=self.conversation.messages,
            tools=tuple(self.tools),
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

    def _execute_tools(
        self,
        response: ProviderMessage,
    ) -> None:
        """Execute all tools requested by the model."""

        for raw_tool_call in response.tool_calls:

            tool_call = ToolCall(
                name=raw_tool_call.name,
                arguments=raw_tool_call.arguments,
                id=raw_tool_call.id,
            )

            _logger.info(
                "Executing tool call.",
                extra={
                    "event": "agent_tool_call",
                    "tool_name": tool_call.name,
                    "tool_call_id": tool_call.id,
                    "arguments": tool_call.arguments,
                },
            )

            result = self._execute_tool(tool_call)

            # The id ties this result back to the call above, so a
            # turn requesting several tools stays unambiguous.
            self.conversation.add_tool_result(
                serialize_mcp_tool_result(result),
                tool_call_id=tool_call.id,
                name=tool_call.name,
            )

    def _execute_tool(
        self,
        tool_call: object,
    ) -> MCPToolResult:
        """Execute a single tool call."""

        if not isinstance(tool_call, ToolCall):

            _logger.warning(
                "Invalid tool call received.",
                extra={
                    "event": "agent_invalid_tool_call",
                    "tool_call_repr": repr(tool_call),
                },
            )

            return MCPToolResult.error(
                "The model returned an invalid tool call."
            )

        _logger.debug(
            "Calling tool.",
            extra={
                "event": "agent_tool_call_start",
                "tool_name": tool_call.name,
                "arguments": tool_call.arguments,
                "signature": tool_call.signature,
            },
        )

        try:
            result = self.executor.execute(tool_call)

        except Exception as exc:

            _logger.exception(
                "Tool raised unexpected exception.",
                extra={
                    "event": "agent_tool_exception",
                    "tool_name": tool_call.name,
                    "error": str(exc),
                },
            )

            return MCPToolResult.error(
                f"Tool '{tool_call.name}' failed: {exc}"
            )

        _logger.info(
            "Tool execution completed.",
            extra={
                "event": "agent_tool_call_completed",
                "tool_name": tool_call.name,
                "is_error": result.is_error,
                "result_preview": result.text[:200],
            },
        )

        return result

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
            f"agent iterations "
            f"({self.config.max_iterations}) "
            "before finishing the request."
        )
