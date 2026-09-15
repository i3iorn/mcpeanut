from __future__ import annotations

from mcpeanut.logging import get_logger
from mcpeanut.mcp_client import MCPToolResult

from .conversation import Conversation
from .providers import ProviderMessage
from .tools import ToolCall, ToolExecutor
from .tools.serialize import serialize_mcp_tool_result

_logger = get_logger("runner-runner")

# ============================================================
# Running the tool calls a model asked for
# ============================================================
#
# Turning an assistant turn's tool_calls into answering tool
# messages: execute each one, wrap failures as results rather
# than exceptions, and record every result against the call id
# that requested it.
#
# Separate from the runner loop because it is the half that talks
# to the outside world. The loop decides whether to keep going;
# this decides what actually happened when it did.
#


class ToolRunner:
    """Executes a model's requested tool calls into a Conversation."""

    def __init__(self, executor: ToolExecutor) -> None:
        self.executor = executor

    def run_tool_calls(
        self,
        response: ProviderMessage,
        conversation: Conversation,
    ) -> None:
        """Execute every tool the model asked for, recording each
        result against the call that requested it."""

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
            conversation.add_tool_result(
                serialize_mcp_tool_result(result),
                tool_call_id=tool_call.id,
                name=tool_call.name,
            )

    def _validate_tool_call(self, tool_call: object) -> bool:
        if not isinstance(tool_call, ToolCall):
            _logger.warning(
                "Invalid tool call received.",
                extra={
                    "event": "agent_invalid_tool_call",
                    "tool_call_repr": repr(tool_call),
                },
            )
            return False
        return True

    def _run_single_tool(self, tool_call: ToolCall) -> MCPToolResult:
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
            return self.executor.execute(tool_call)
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

    def _log_tool_result(self, result: MCPToolResult, tool_name: str = "") -> None:
        _logger.info(
            "Tool execution completed.",
            extra={
                "event": "agent_tool_call_completed",
                "tool_name": tool_name,
                "is_error": result.is_error,
                "result_preview": result.text[:200] if hasattr(result, 'text') else '',
            },
        )

    def _execute_tool(
        self,
        tool_call: object,
    ) -> MCPToolResult:
        """Execute a single tool call."""

        if not self._validate_tool_call(tool_call):
            return MCPToolResult.error(
                "The model returned an invalid tool call."
            )

        result = self._run_single_tool(tool_call)
        self._log_tool_result(result, tool_name=tool_call.name)
        return result
