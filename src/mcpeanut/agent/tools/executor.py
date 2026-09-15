from __future__ import annotations

import dataclasses

from mcpeanut.config import MAX_TOOL_RESULT_CHARS
from mcpeanut.mcp_client import MCPToolResult

from .call import ToolCall
from .registry import ToolRegistry
from mcpeanut.logging import get_logger
from ...mcp_client.server_manager import MCPServerManager

_logger = get_logger("runner.executor")


class ToolExecutor:
    """Validates and executes model tool calls."""

    def __init__(
        self,
        mcp: MCPServerManager,
        registry: ToolRegistry,
        max_result_chars: int = MAX_TOOL_RESULT_CHARS,
    ) -> None:

        self.mcp = mcp
        self.registry = registry
        self.max_result_chars = max_result_chars
        self._failed_calls: set[str] = set()

    def reset_failure_memory(self) -> None:
        """
        Forget every call signature previously recorded as failed.

        The "don't repeat known failures" guard below is meant to
        stop one model from looping on the same bad call within a
        single request. A caller that reuses one ToolExecutor
        across otherwise-unrelated requests (the orchestrator
        reuses one for its whole process lifetime, since it's
        cheaper than rebuilding tool wiring per prompt) must call
        this at the start of each request — otherwise a failure in
        one conversation permanently and silently blocks a
        legitimate retry of the same call in a completely
        different, later conversation.
        """

        self._failed_calls.clear()

    def execute(
        self,
        call: ToolCall,
    ) -> MCPToolResult:
        """Execute a tool call."""

        # ----------------------------------------------------
        # Verify tool exists
        # ----------------------------------------------------

        if not self.registry.contains(
            call.name
        ):

            return self._error(
                f"Unknown MCP tool: {call.name}"
            )

        # ----------------------------------------------------
        # Don't repeat known failures
        # ----------------------------------------------------

        if call.signature in self._failed_calls:

            return self._error(
                f"Tool '{call.name}' failed previously "
                "with the same arguments. "
                "Try a different approach."
            )

        # ----------------------------------------------------
        # Execute
        # ----------------------------------------------------

        try:

            result = self.mcp.call_tool(
                call.name,
                call.arguments,
            )

            return self._truncate(result)

        except Exception as exc:

            # This is the JSON-RPC round trip to the MCP server —
            # connection drops, server crashes, malformed
            # responses, and timeouts all surface here. Log the
            # full traceback; the caller only sees a short
            # message.
            _logger.exception(
                "MCP call_tool('%s') raised an exception",
                call.name,
            )

            self._failed_calls.add(
                call.signature
            )

            return self._error(
                f"Tool '{call.name}' failed: {exc}"
            )

    @staticmethod
    def _error(
        message: str,
    ) -> MCPToolResult:
        return MCPToolResult.error(
            message
        )

    def _truncate(
        self,
        result: MCPToolResult,
    ) -> MCPToolResult:
        """
        Cap a successful tool result's text so one oversized
        output (a huge file read, a broad search) can't blow
        past the model's context budget. Applied uniformly here
        rather than per-tool, so no tool implementation needs to
        reimplement this policy.
        """

        if result.is_error:
            return result

        text = result.text

        if len(text) <= self.max_result_chars:
            return result

        truncated_text = text[: self.max_result_chars]

        _logger.debug(
            "Truncated tool result: %d -> %d chars (max_result_chars=%d)",
            len(text), len(truncated_text), self.max_result_chars,
        )

        notice = (
            f"\n\n[Result truncated: {len(text):,} characters "
            f"exceeded the {self.max_result_chars:,}-character "
            "limit. Narrow your request (e.g. a smaller range, "
            "tighter filter, or pagination) for the rest.]"
        )

        return dataclasses.replace(
            result,
            content=[
                {
                    "type": "text",
                    "text": truncated_text + notice,
                }
            ],
            metadata={
                **result.metadata,
                "truncated": True,
                "original_length": len(text),
            },
        )
