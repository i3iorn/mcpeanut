from __future__ import annotations

import concurrent.futures
import hashlib
import json
from dataclasses import dataclass
from typing import Any

from peanut_logging import get_logger, get_run_id
from peanut_core.stop import StopRequest, StopRequested
from peanut_mcp import MCPToolResult
from peanut_tools import ToolCall, ToolExecutor, serialize_mcp_tool_result

from .conversation import Conversation
from .tool_policy import ToolPolicy
from peanut_providers import ProviderMessage

_logger = get_logger("runner-runner")


@dataclass(frozen=True, slots=True)
class ToolRunSummary:
    requested: int = 0
    executed: int = 0
    skipped: int = 0
    failures: int = 0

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

    def __init__(
        self,
        executor: ToolExecutor,
        *,
        lessons=None,
        provider_info=None,
        policy: ToolPolicy | None = None,
        approval_callback=None,
    ) -> None:
        self.executor = executor
        self.lessons = lessons
        self.provider_info = provider_info
        self.policy = policy or ToolPolicy()
        self.approval_callback = approval_callback

    def _record_tool_lesson(
        self,
        tool_call: ToolCall,
        signature: str,
        detail: str,
        *,
        error_type: str,
    ) -> None:
        if self.lessons is None:
            return
        try:
            tool_def = self.executor.registry.get(tool_call.name)
            schema_hash = ""
            if tool_def is not None:
                schema_hash = hashlib.sha256(
                    json.dumps(
                        tool_def.input_schema or {},
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        default=str,
                    ).encode("utf-8")
                ).hexdigest()
            tools_fingerprint = hashlib.sha256(
                json.dumps(
                    [
                        item.to_dict()
                        for item in self.executor.registry.definitions
                    ],
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                ).encode("utf-8")
            ).hexdigest()
            provider_name, model_name = "", ""
            if callable(self.provider_info):
                provider_name, model_name = self.provider_info()
            self.lessons.record(
                signature,
                detail,
                source="agent_loop",
                role="agent_loop",
                tool_name=tool_call.name,
                tool_schema_hash=schema_hash,
                tools_fingerprint=tools_fingerprint,
                run_id=get_run_id(),
                provider=provider_name,
                model=model_name,
                error_type=error_type,
            )
        except Exception:  # pragma: no cover - best-effort memory
            pass

    def _record_result_lesson(
        self, tool_call: ToolCall, result: MCPToolResult
    ) -> None:
        validation_errors = (
            result.metadata.get("validation_errors")
            if isinstance(result.metadata, dict)
            else None
        )
        if isinstance(result.metadata, dict) and result.metadata.get(
            "policy_denied"
        ):
            lesson_signature = str(
                result.error_message or result.text[:200]
            )
            lesson_error_type = "policy"
        elif isinstance(validation_errors, list) and validation_errors:
            lesson_signature = str(validation_errors[0])
            lesson_error_type = "validation"
        else:
            lesson_signature = result.error_message or result.text[:200]
            lesson_error_type = "execution"
        self._record_tool_lesson(
            tool_call,
            lesson_signature,
            f"Tool {tool_call.name} failed: {result.text[:500]}",
            error_type=lesson_error_type,
        )

    def _execute_readonly_batch(
        self,
        indexed_calls: list[tuple[int, Any]],
        conversation: Conversation,
        stop: StopRequest | None,
    ) -> tuple[dict[int, MCPToolResult], bool]:
        """Run independent read-only calls concurrently; preserve order.

        Returns ``(results_by_index, stop_after)``. If a stop lands while
        waiting, unstarted futures are cancelled and get explicit cancelled
        tool results so the conversation stays valid.
        """

        budget = self._result_char_budget(conversation)

        def run_one(raw_call):
            tool_call = ToolCall(
                name=raw_call.name,
                arguments=raw_call.arguments,
                id=raw_call.id,
            )
            return self._execute_tool(
                tool_call, max_result_chars=budget
            )

        results: dict[int, MCPToolResult] = {}
        stop_after = False
        max_workers = min(4, len(indexed_calls))
        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers
        )
        try:
            futures = {
                pool.submit(run_one, raw_call): index
                for index, raw_call in indexed_calls
            }
            pending = set(futures)
            while pending:
                done, pending = concurrent.futures.wait(
                    pending,
                    timeout=0.05,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for future in done:
                    index = futures[future]
                    try:
                        results[index] = future.result()
                    except Exception as exc:  # pragma: no cover - defensive
                        results[index] = MCPToolResult.error(
                            f"Tool call failed: {exc}"
                        )
                if stop is not None and stop.requested:
                    stop_after = True
                    for future in list(pending):
                        index = futures[future]
                        if future.cancel() or future.done():
                            if future.done() and not future.cancelled():
                                try:
                                    results[index] = future.result()
                                except Exception as exc:  # pragma: no cover
                                    results[index] = MCPToolResult.error(
                                        f"Tool call failed: {exc}"
                                    )
                            else:
                                results[index] = MCPToolResult(
                                    content=[
                                        {
                                            "type": "text",
                                            "text": "Tool call cancelled by the user before execution.",
                                        }
                                    ]
                                )
                        else:
                            # Already running; cannot be interrupted safely.
                            results[index] = MCPToolResult(
                                content=[
                                    {
                                        "type": "text",
                                        "text": "Tool call cancelled by the user.",
                                    }
                                ]
                            )
                    pending.clear()
                    break
        finally:
            pool.shutdown(wait=False if stop_after else True, cancel_futures=stop_after)
        return results, stop_after

    def run_tool_calls(
        self,
        response: ProviderMessage,
        conversation: Conversation,
        *,
        stop: StopRequest | None = None,
        skip_ids: dict[str, str] | None = None,
    ) -> ToolRunSummary:
        """Execute every tool the model asked for, recording each
        result against the call that requested it.

        Independent read-only calls in one turn (MCP readOnlyHint) run
        concurrently, with results appended in the original call order.
        Side-effecting/mutating tools and mixed batches stay sequential.
        If a stop is requested between tool calls, every remaining call
        gets an explicit cancelled tool result before StopRequested is
        raised — leaving an assistant tool_calls message without matching
        tool results would make the conversation invalid for the next turn.
        Per-server transport timeouts remain enforced by MCP config.

        `skip_ids` maps tool_call ids to a reason: those calls get an
        explanatory tool result instead of executing (used for repeated
        duplicate calls that cannot make progress).
        """

        raw_calls = tuple(response.tool_calls)
        requested = len(raw_calls)
        executed = 0
        skipped = 0
        failures = 0
        skip_ids = skip_ids or {}

        candidates = [
            (index, raw)
            for index, raw in enumerate(raw_calls)
            if raw.id not in skip_ids
        ]
        all_read_only = bool(candidates) and all(
            (tool_def := self.executor.registry.get(raw.name)) is not None
            and tool_def.read_only
            for _index, raw in candidates
        )

        if len(candidates) > 1 and all_read_only:
            results_by_index, stop_after = self._execute_readonly_batch(
                candidates, conversation, stop
            )
            for index, raw_call in enumerate(raw_calls):
                skip_reason = skip_ids.get(raw_call.id)
                if skip_reason is not None:
                    _logger.info(
                        "Skipping repeated duplicate tool call.",
                        extra={
                            "event": "agent_tool_call_duplicate_skipped",
                            "tool_name": raw_call.name,
                            "tool_call_id": raw_call.id,
                        },
                    )
                    conversation.add_tool_result(
                        skip_reason,
                        tool_call_id=raw_call.id,
                        name=raw_call.name,
                    )
                    skipped += 1
                    continue
                result = results_by_index[index]
                executed += 1
                if result.is_error:
                    failures += 1
                    tool_call = ToolCall(
                        name=raw_call.name,
                        arguments=raw_call.arguments,
                        id=raw_call.id,
                    )
                    self._record_result_lesson(tool_call, result)
                conversation.add_tool_result(
                    serialize_mcp_tool_result(result),
                    tool_call_id=raw_call.id,
                    name=raw_call.name,
                )
            if stop_after:
                raise StopRequested()
            return ToolRunSummary(
                requested=requested,
                executed=executed,
                skipped=skipped,
                failures=failures,
            )

        for index, raw_tool_call in enumerate(raw_calls):
            # The first call is already in flight when the model turn
            # completed; a stop that landed during that model call lets
            # it finish. Subsequent calls in the same turn are cancelled.
            if index > 0 and stop is not None and stop.requested:
                self._cancel_remaining(raw_calls[index:], conversation)
                raise StopRequested()

            skip_reason = (skip_ids or {}).get(raw_tool_call.id)
            if skip_reason is not None:
                _logger.info(
                    "Skipping repeated duplicate tool call.",
                    extra={
                        "event": "agent_tool_call_duplicate_skipped",
                        "tool_name": raw_tool_call.name,
                        "tool_call_id": raw_tool_call.id,
                    },
                )
                conversation.add_tool_result(
                    skip_reason,
                    tool_call_id=raw_tool_call.id,
                    name=raw_tool_call.name,
                )
                skipped += 1
                continue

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

            result = self._execute_tool(
                tool_call,
                max_result_chars=self._result_char_budget(conversation),
            )
            executed += 1
            if result.is_error:
                failures += 1
                self._record_result_lesson(tool_call, result)

            # The id ties this result back to the call above, so a
            # turn requesting several tools stays unambiguous.
            conversation.add_tool_result(
                serialize_mcp_tool_result(result),
                tool_call_id=tool_call.id,
                name=tool_call.name,
            )

        return ToolRunSummary(
            requested=requested,
            executed=executed,
            skipped=skipped,
            failures=failures,
        )

    def _cancel_remaining(self, raw_calls, conversation: Conversation) -> None:
        for raw_call in raw_calls:
            conversation.add_tool_result(
                "Tool call cancelled by the user before execution.",
                tool_call_id=raw_call.id,
                name=raw_call.name,
            )

    def _result_char_budget(self, conversation: Conversation) -> int | None:
        """Scale one tool result to the conversation's token budget.

        Large models keep the executor's full cap; small-window models
        get a result budget proportional to inputs left after the
        output reserve.
        """

        max_tokens = getattr(conversation.limits, "max_tokens", None)
        executor_cap = getattr(self.executor, "max_result_chars", None)
        if not isinstance(max_tokens, int) or max_tokens <= 0:
            return executor_cap if isinstance(executor_cap, int) else None
        # Give one tool result at most ~35% of the input-token budget,
        # converted with the same conservative 4 chars/token heuristic.
        budget = max(400, int(max_tokens * 4 * 0.35))
        if isinstance(executor_cap, int) and executor_cap > 0:
            budget = min(budget, executor_cap)
        return budget

    def _execute_tool(
        self,
        tool_call: ToolCall,
        *,
        max_result_chars: int | None = None,
    ) -> MCPToolResult:
        """Execute one tool call, wrapping failures as results.

        ToolExecutor.execute already handles expected tool failures
        (unknown tool, invalid arguments) by returning an error
        result; the try/except below is only for exceptions it was
        never meant to produce, so the turn is still answered rather
        than aborted.
        """

        tool_call, validation_error = self._validate_and_coerce(tool_call)
        if validation_error is not None:
            return validation_error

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
            if max_result_chars is not None:
                result = self.executor.execute(
                    tool_call, max_result_chars=max_result_chars
                )
            else:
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
            result = MCPToolResult.error(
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

    def _validate_and_coerce(
        self, tool_call: ToolCall
    ) -> tuple[ToolCall, MCPToolResult | None]:
        """Normalize small-model argument drift and validate locally.

        Returns ``(possibly_coerced_call, error_result_or_None)``. On a
        validation failure the MCP server is never called; the model
        gets a specific correction message plus the expected schema.
        """

        import json

        from mcpeanut.orchestration.validation import (
            coerce_arguments,
            validate_call,
        )

        registry = self.executor.registry
        tool_def = registry.get(tool_call.name)

        denial = self.policy.denial_reason(tool_call.name, tool_def)
        if denial is not None:
            _logger.warning(
                "Plain-loop tool call blocked by policy.",
                extra={
                    "event": "agent_tool_call_denied",
                    "tool_name": tool_call.name,
                    "reason": denial,
                },
            )
            return tool_call, MCPToolResult(
                content=[{"type": "text", "text": denial}],
                metadata={"policy_denied": True, "reason": denial},
                is_error=True,
                error_message=denial,
            )

        if self.policy.requires_approval(tool_def):
            approved = False
            if callable(self.approval_callback):
                try:
                    approved = bool(
                        self.approval_callback(tool_call.name, tool_def)
                    )
                except Exception:
                    _logger.warning(
                        "Tool approval callback failed.", exc_info=True
                    )
                    approved = False
            if not approved:
                reason = (
                    f"Tool '{tool_call.name}' is mutating and requires "
                    "explicit approval; approval was not granted."
                )
                _logger.warning(
                    "Mutating tool call denied without approval.",
                    extra={
                        "event": "agent_tool_call_approval_denied",
                        "tool_name": tool_call.name,
                    },
                )
                return tool_call, MCPToolResult(
                    content=[{"type": "text", "text": reason}],
                    metadata={
                        "policy_denied": True,
                        "reason": "approval_required",
                    },
                    is_error=True,
                    error_message=reason,
                )

        known_names = {tool.name for tool in registry.definitions}
        arguments = tool_call.arguments
        coercions: list[str] = []
        if tool_def is not None and isinstance(arguments, dict):
            normalized, coercions = coerce_arguments(
                tool_def.input_schema or {},
                arguments,
            )
            if coercions:
                arguments = normalized
                _logger.info(
                    "Coerced plain-loop tool arguments to schema types.",
                    extra={
                        "event": "agent_tool_arguments_coerced",
                        "tool_name": tool_call.name,
                        "coercions": coercions,
                    },
                )
                tool_call = ToolCall(
                    name=tool_call.name,
                    arguments=arguments,
                    id=tool_call.id,
                )

        errors = validate_call(
            tool_call.name,
            tool_call.arguments,
            known_tool_names=known_names,
            input_schema=(
                tool_def.input_schema if tool_def is not None else None
            ),
        )
        if not errors:
            return tool_call, None

        schema_note = ""
        if tool_def is not None:
            schema_note = (
                f" {tool_call.name}'s expected schema: "
                f"{json.dumps(tool_def.input_schema, ensure_ascii=False)}."
            )
        message = (
            "That tool call was invalid: "
            + "; ".join(errors)
            + ". Call an appropriate tool again, correcting these issues."
            + schema_note
        )
        _logger.warning(
            "Plain-loop tool call failed validation.",
            extra={
                "event": "agent_tool_call_invalid",
                "tool_name": tool_call.name,
                "validation_errors": errors,
                "coercions": coercions,
            },
        )
        return tool_call, MCPToolResult(
            content=[{"type": "text", "text": message}],
            metadata={"validation_errors": list(errors)},
            is_error=True,
            error_message=message,
        )
