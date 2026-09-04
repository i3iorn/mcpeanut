from __future__ import annotations

import json
from dataclasses import dataclass

from ..logging import get_logger
from ..mcp_client import MCPToolCaller, MCPToolResult
from ..config import DEFAULT_MAX_ITERATIONS, SYSTEM_PROMPT, SHOW_SPINNER
from ..presentation import output
from ..presentation.spinner import Spinner

from .ollama_client import OllamaMessage, OllamaConfig,  OllamaClient
from .tools import ToolCall, ToolExecutor, ToolRegistry

_logger = get_logger("agent")


# ============================================================
# Configuration
# ============================================================


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Runtime configuration for an MCPeanut agent."""

    max_iterations: int = DEFAULT_MAX_ITERATIONS

    def __post_init__(self) -> None:

        if self.max_iterations <= 0:
            _logger.error(
                "Invalid agent configuration.",
                extra={
                    "event": "agent_config_invalid",
                    "max_iterations": self.max_iterations,
                },
            )
            raise ValueError("max_iterations must be greater than zero.")

        _logger.debug(
            "Agent configuration initialized.",
            extra={
                "event": "agent_config_initialized",
                "max_iterations": self.max_iterations,
            },
        )


# ============================================================
# Conversation
# ============================================================


class Conversation:
    """Conversation state maintained by the agent."""

    def __init__(
        self,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:

        self.system_prompt = system_prompt
        self.messages: list[dict] = []

        _logger.debug(
            "Conversation object created.",
            extra={
                "event": "conversation_created",
                "system_prompt_preview": system_prompt[:200],
            },
        )


    # --------------------------------------------------------
    # Lifecycle
    # --------------------------------------------------------

    def reset(
        self,
        prompt: str,
    ) -> None:
        """Start a new conversation."""

        prompt = prompt.strip()

        if not prompt:
            _logger.error(
                "Conversation reset failed: empty prompt.",
                extra={"event": "conversation_reset_failed"},
            )
            raise ValueError("prompt must not be empty.")

        self.messages = [
            {
                "role": "system",
                "content": self.system_prompt,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]

        _logger.info(
            "Conversation reset.",
            extra={
                "event": "conversation_reset",
                "initial_user_prompt": prompt,
                "message_count": len(self.messages),
            },
        )

    # --------------------------------------------------------
    # Messages
    # --------------------------------------------------------

    def add(
        self,
        message: dict,
    ) -> None:
        """Append a message to the conversation."""

        self.messages.append(message)

        _logger.debug(
            "Message added to conversation.",
            extra={
                "event": "conversation_message_added",
                "role": message.get("role"),
                "content_preview": str(message.get("content", ""))[:200],
                "message_count": len(self.messages),
            },
        )

    def add_assistant(
        self,
        message: OllamaMessage,
    ) -> None:
        """Append an assistant message."""

        msg_dict = message.to_dict()
        self.add(msg_dict)

        _logger.debug(
            "Assistant message added.",
            extra={
                "event": "assistant_message_added",
                "content_preview": msg_dict.get("content", "")[:200],
            },
        )

    def add_tool_result(
        self,
        result: MCPToolResult,
    ) -> None:
        """Append a tool result."""

        serialized = self._serialize_result(result)

        self.add(
            {
                "role": "tool",
                "content": serialized,
            }
        )

        _logger.debug(
            "Tool result added to conversation.",
            extra={
                "event": "tool_result_added",
                "is_error": result.is_error,
                "content_preview": serialized[:200],
            },
        )

    # --------------------------------------------------------
    # Serialization
    # --------------------------------------------------------

    @staticmethod
    def _serialize_result(
        result: MCPToolResult,
    ) -> str:
        """Serialize a tool result for the model."""

        serialized = json.dumps(
            result.to_dict(),
            indent=2,
            ensure_ascii=False,
        )

        _logger.debug(
            "Tool result serialized.",
            extra={
                "event": "tool_result_serialized",
                "is_error": result.is_error,
                "serialized_preview": serialized[:200],
            },
        )

        return serialized

# ============================================================
# Agent
# ============================================================


class Agent:
    """MCPeanut agent.

    Coordinates the language model, conversation state,
    tool registry, tool execution, and agent loop.
    """

    def __init__(
        self,
        ollama: OllamaClient,
        tools: ToolRegistry,
        mcp: MCPToolCaller,
        config: AgentConfig | None = None,
    ) -> None:

        self.ollama = ollama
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
                "model": ollama.model,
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

        self.conversation.reset(prompt)

        output.verbosity(
            1,
            f"Starting agent loop (max_iterations={self.config.max_iterations})."
        )

        spinner = None

        if SHOW_SPINNER:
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

            self.conversation.add_assistant(response)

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

    def _ask_model(self) -> OllamaMessage:
        """Ask Ollama for the next agent response."""

        output.verbosity(2,
            f"Sending {len(self.conversation.messages)} message(s) "
            f"to '{self.ollama.model}'."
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
                "model": self.ollama.model,
                "tool_schema_count": len(self.tools),
            },
        )

        response = self.ollama.chat(
            messages=self.conversation.messages,
            tools=self.tools.to_ollama(),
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
        response: OllamaMessage,
    ) -> None:
        """Execute all tools requested by the model."""

        for raw_tool_call in response.tool_calls:

            tool_call = ToolCall(
                name=raw_tool_call.name,
                arguments=raw_tool_call.arguments,
            )

            _logger.info(
                "Executing tool call.",
                extra={
                    "event": "agent_tool_call",
                    "tool_name": tool_call.name,
                    "arguments": tool_call.arguments,
                },
            )

            result = self._execute_tool(tool_call)

            self.conversation.add_tool_result(result)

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

        self.conversation.add(
            {
                "role": "user",
                "content": (
                    "Please provide a response to "
                    "the user's request."
                ),
            }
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


# ============================================================
# Convenience API
# ============================================================


def run_agent(
    model: str,
    prompt: str,
    mcp: MCPToolCaller,
    tools: ToolRegistry,
    max_iterations: int,
    context_length: int,
    max_output_tokens: int,
) -> str:
    """Run an MCPeanut agent."""

    ollama = OllamaClient(
        OllamaConfig(
            model=model,
            context_length=context_length,
            max_output_tokens=max_output_tokens
        )
    )

    config = AgentConfig(
        max_iterations=max_iterations,
    )

    agent = Agent(
        ollama=ollama,
        tools=tools,
        mcp=mcp,
        config=config,
    )

    return agent.run(
        prompt
    )
