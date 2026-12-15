from __future__ import annotations

import dataclasses

from peanut_mcp import MCPToolResult

from peanut_core.tools import ToolCall
from .registry import ToolRegistry
from peanut_logging import get_logger
from peanut_mcp import MCPServerManager

_logger = get_logger("runner.executor")


class ToolExecutor:
    """Validates and executes model tool calls."""

    def __init__(
        self,
        mcp: MCPServerManager,
        registry: ToolRegistry,
        max_result_chars: int = 8000,
    ) -> None:

        self.mcp = mcp
        self.registry = registry
        self.max_result_chars = max_result_chars
        self._failed_calls: dict[str, str] = {}
        self._successful_calls: dict[str, MCPToolResult] = {}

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
        self._successful_calls.clear()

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

        tool_definition = self.registry.get(call.name)

        # ----------------------------------------------------
        # Don't repeat known failures
        # ----------------------------------------------------

        if call.signature in self._failed_calls:

            prior_error = self._failed_calls[call.signature]
            detail = f" Last error: {prior_error}" if prior_error else ""
            return self._error(
                f"Tool '{call.name}' failed previously "
                "with the same arguments. "
                f"Try a different approach.{detail}"
            )

        # ----------------------------------------------------
        # Replay cached read-only results within this run
        # ----------------------------------------------------

        if call.signature in self._successful_calls:
            cached = self._successful_calls[call.signature]
            _logger.info(
                "Returning cached read-only tool result.",
                extra={
                    "event": "tool_call_cache_hit",
                    "tool_name": call.name,
                },
            )
            return dataclasses.replace(
                cached,
                content=[
                    {
                        "type": "text",
                        "text": (
                            cached.text
                            + "\n\n[Duplicate call: returned the cached "
                            "result from the earlier identical call in this "
                            "run; the tool was not re-executed.]"
                        ),
                    }
                ],
                metadata={**cached.metadata, "cache_hit": True},
            )

        # ----------------------------------------------------
        # Execute
        # ----------------------------------------------------

        try:

            result = self._truncate(
                self.mcp.call_tool(
                    call.name,
                    call.arguments,
                )
            )

            if result.is_error:
                # Tool-level failures (not just raised exceptions) must
                # also enter failure memory, or the model can loop on an
                # identical failing call forever.
                error_text = result.error_message or result.text[:200]
                self._failed_calls[call.signature] = str(error_text)
                _logger.info(
                    "Tool returned an error result; blocking repeat.",
                    extra={
                        "event": "tool_call_error_result",
                        "tool_name": call.name,
                        "error": error_text,
                    },
                )
            elif tool_definition is not None and tool_definition.read_only:
                self._successful_calls[call.signature] = result

            return result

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

            self._failed_calls[call.signature] = str(exc)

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
