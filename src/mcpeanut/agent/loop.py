from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from peanut_logging import get_logger
from peanut_core.stop import StopRequest, StopRequested

if TYPE_CHECKING:
    from .agent import Agent

_logger = get_logger("agent.loop")

StopReason = Literal["answer", "iteration_limit", "empty", "no_progress"]

_FINAL_ANSWER_NUDGE = (
    "You have reached the tool-call iteration limit. Provide your best "
    "final answer using the information already gathered. Do not call "
    "any more tools."
)

_NO_PROGRESS_NUDGE = (
    "The same tool calls were repeated without making progress. If you hit "
    "a blocker, briefly explain it, then provide your best final answer "
    "using the information already gathered. Do not call any more tools."
)

_DUPLICATE_CALL_WARNING = (
    "This exact tool call was already attempted in this run; its earlier "
    "result is above. Do not repeat it: use a different tool or "
    "arguments, or answer with the information you already have."
)


@dataclass(frozen=True, slots=True)
class AgentResult:
    """Structured outcome of one agent run.

    The loop no longer communicates termination by the shape of the
    returned string (a model could emit the literal limit message and
    be misclassified). Callers get the final text plus an explicit
    stop reason and the number of loop iterations spent.
    """

    content: str
    stop_reason: StopReason
    iterations: int
    run_id: str = ""
    tool_calls: int = 0
    tool_failures: int = 0
    skipped_duplicates: int = 0
    estimated_tokens: int = 0


def _tool_call_signature(call) -> str:
    try:
        arguments = json.dumps(
            call.arguments or {},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
    except (TypeError, ValueError):
        arguments = repr(call.arguments)
    return f"{call.name}:{arguments}"


class AgentLoop:
    """Separated runner loop — Agent no longer owns iteration logic."""

    def __init__(self, agent: "Agent") -> None:
        self.agent = agent

    def run(
        self, stop: StopRequest | None = None, spinner: object | None = None
    ) -> AgentResult:
        agent = self.agent
        max_iterations = agent.config.max_iterations
        seen_tool_signatures: set[str] = set()
        consecutive_empty = 0
        no_progress_streak = 0
        total_tool_calls = 0
        total_tool_failures = 0
        total_skipped = 0

        def make_result(
            content: str,
            stop_reason: StopReason,
            iterations: int,
        ) -> AgentResult:
            return AgentResult(
                content=content,
                stop_reason=stop_reason,
                iterations=iterations,
                tool_calls=total_tool_calls,
                tool_failures=total_tool_failures,
                skipped_duplicates=total_skipped,
                estimated_tokens=agent.conversation.estimated_tokens,
            )

        for iteration in range(max_iterations):
            self._raise_if_stopped(agent, stop)

            self._set_budget_context(agent, iteration, max_iterations)

            response = agent._ask_model(spinner=spinner)
            if not (response.is_empty and not response.has_tool_calls):
                agent.conversation.add_message(
                    response.to_conversation_message()
                )
            if response.has_tool_calls:
                consecutive_empty = 0
                signatures = [
                    _tool_call_signature(call)
                    for call in response.tool_calls
                ]
                skip_ids: dict[str, str] = {}
                for call, signature in zip(response.tool_calls, signatures):
                    if signature in seen_tool_signatures:
                        skip_ids[call.id] = _DUPLICATE_CALL_WARNING

                all_repeated = len(skip_ids) == len(response.tool_calls)
                try:
                    summary = agent.tool_runner.run_tool_calls(
                        response,
                        agent.conversation,
                        stop=stop,
                        skip_ids=skip_ids,
                    )
                except StopRequested:
                    raise StopRequested(
                        partial_answer=self._partial_answer_text(agent)
                    )
                seen_tool_signatures.update(signatures)
                total_tool_calls += summary.requested
                total_tool_failures += summary.failures
                total_skipped += summary.skipped
                self._log_iteration(
                    agent,
                    iteration,
                    max_iterations,
                    response_kind="tool_calls",
                    tool_names=[c.name for c in response.tool_calls],
                    tool_signatures=signatures,
                    summary=summary,
                )

                if all_repeated:
                    no_progress_streak += 1
                    _logger.warning(
                        "Tool calls repeated with no progress.",
                        extra={
                            "event": "agent_no_progress",
                            "iteration": iteration + 1,
                            "streak": no_progress_streak,
                            "tool_names": [
                                call.name for call in response.tool_calls
                            ],
                        },
                    )
                    if no_progress_streak >= agent.config.no_progress_limit:
                        return self._finish_with_final_answer(
                            agent,
                            stop_reason="no_progress",
                            iterations=iteration + 1,
                            stop=stop,
                            spinner=spinner,
                            nudge=_NO_PROGRESS_NUDGE,
                            tool_calls=total_tool_calls,
                            tool_failures=total_tool_failures,
                            skipped_duplicates=total_skipped,
                        )
                else:
                    no_progress_streak = 0
                continue

            if not response.is_empty:
                self._log_iteration(
                    agent,
                    iteration,
                    max_iterations,
                    response_kind="answer",
                )
                return make_result(
                    response.content.strip(),
                    "answer",
                    iteration + 1,
                )

            consecutive_empty += 1
            if (
                consecutive_empty >= agent.config.max_empty_retries
                or self._is_last_iteration(iteration, max_iterations)
            ):
                _logger.warning(
                    "Model returned empty responses; giving up.",
                    extra={
                        "event": "agent_empty_cap",
                        "iteration": iteration + 1,
                        "consecutive_empty": consecutive_empty,
                    },
                )
                self._log_iteration(
                    agent,
                    iteration,
                    max_iterations,
                    response_kind="empty",
                )
                return make_result(
                    self._empty_response_message(),
                    "empty",
                    iteration + 1,
                )

            _logger.debug(
                "Model returned empty response; retrying.",
                extra={
                    "event": "agent_empty_retry",
                    "iteration": iteration + 1,
                },
            )
            self._request_response(agent)
            continue

        # The loop ended because every iteration produced tool calls.
        # Give the model one final, tool-free turn to synthesize what it
        # learned instead of discarding the work as an error string.
        return self._finish_after_iteration_limit(
            agent,
            max_iterations=max_iterations,
            stop=stop,
            spinner=spinner,
            tool_calls=total_tool_calls,
            tool_failures=total_tool_failures,
            skipped_duplicates=total_skipped,
        )

    def _log_iteration(
        self,
        agent: "Agent",
        iteration: int,
        max_iterations: int,
        *,
        response_kind: str,
        tool_names=(),
        tool_signatures=(),
        summary=None,
    ) -> None:
        extra = {
            "event": "agent_iteration",
            "iteration": iteration + 1,
            "max_iterations": max_iterations,
            "response_kind": response_kind,
            "message_count": len(agent.conversation.messages),
            "estimated_tokens": agent.conversation.estimated_tokens,
            "tool_names": list(tool_names),
            "tool_signatures": list(tool_signatures),
        }
        if summary is not None:
            extra.update(
                {
                    "tool_calls_requested": summary.requested,
                    "tool_calls_executed": summary.executed,
                    "tool_calls_skipped": summary.skipped,
                    "tool_failures": summary.failures,
                }
            )
        _logger.info("Agent loop iteration.", extra=extra)

    def _set_budget_context(
        self,
        agent: "Agent",
        iteration: int,
        max_iterations: int,
    ) -> None:
        remaining = max_iterations - iteration
        note = (
            f"Step {iteration + 1} of {max_iterations} "
            f"(remaining model calls: {remaining})."
        )
        if remaining <= agent.config.budget_warning_iters:
            note += (
                " Wrap up now: avoid new tool calls and answer with the "
                "information you already have."
            )
        agent.conversation.add_context({"iteration_budget": note})

    def _finish_with_final_answer(
        self,
        agent: "Agent",
        *,
        stop_reason: StopReason,
        iterations: int,
        stop: StopRequest | None,
        spinner: object | None,
        nudge: str,
        tool_calls: int = 0,
        tool_failures: int = 0,
        skipped_duplicates: int = 0,
    ) -> AgentResult:
        if stop is not None:
            self._raise_if_stopped(agent, stop)

        agent.conversation.add_context(
            {
                "iteration_budget": (
                    "Final answer turn: no more tool calls are allowed. "
                    "Answer using the information already gathered."
                )
            }
        )
        agent.conversation.add_user(nudge)
        try:
            response = agent._ask_model(spinner=spinner, tools=())
        except Exception as exc:
            _logger.warning(
                "Final-answer turn failed.",
                extra={
                    "event": "agent_final_answer_failed",
                    "stop_reason": stop_reason,
                    "error": str(exc),
                },
            )
            return AgentResult(
                content=self._fallback_final_message(agent, stop_reason),
                stop_reason=stop_reason,
                iterations=iterations,
                tool_calls=tool_calls,
                tool_failures=tool_failures,
                skipped_duplicates=skipped_duplicates,
                estimated_tokens=agent.conversation.estimated_tokens,
            )

        if not response.is_empty:
            agent.conversation.add_message(
                response.to_conversation_message()
            )
            return AgentResult(
                content=response.content.strip(),
                stop_reason=stop_reason,
                iterations=iterations,
                tool_calls=tool_calls,
                tool_failures=tool_failures,
                skipped_duplicates=skipped_duplicates,
                estimated_tokens=agent.conversation.estimated_tokens,
            )

        _logger.warning(
            "Model returned no final answer.",
            extra={
                "event": "agent_final_answer_empty",
                "stop_reason": stop_reason,
                "iterations": iterations,
            },
        )
        return AgentResult(
            content=self._fallback_final_message(agent, stop_reason),
            stop_reason=stop_reason,
            iterations=iterations,
            tool_calls=tool_calls,
            tool_failures=tool_failures,
            skipped_duplicates=skipped_duplicates,
            estimated_tokens=agent.conversation.estimated_tokens,
        )

    def _finish_after_iteration_limit(
        self,
        agent: "Agent",
        *,
        max_iterations: int,
        stop: StopRequest | None,
        spinner: object | None,
        tool_calls: int = 0,
        tool_failures: int = 0,
        skipped_duplicates: int = 0,
    ) -> AgentResult:
        return self._finish_with_final_answer(
            agent,
            stop_reason="iteration_limit",
            iterations=max_iterations,
            stop=stop,
            spinner=spinner,
            nudge=_FINAL_ANSWER_NUDGE,
            tool_calls=tool_calls,
            tool_failures=tool_failures,
            skipped_duplicates=skipped_duplicates,
        )

    @staticmethod
    def _raise_if_stopped(agent: "Agent", stop: StopRequest | None) -> None:
        if stop is None or not stop.requested:
            return
        raise StopRequested(
            partial_answer=AgentLoop._partial_answer_text(agent)
        )

    @staticmethod
    def _partial_answer_text(agent: "Agent") -> str | None:
        """Best-effort summary of work completed before a stop."""

        messages = agent.conversation.messages
        lines: list[str] = []
        for message in messages[-6:]:
            role = message.get("role")
            content = str(message.get("content") or "").strip()
            if role == "assistant" and content:
                lines.append(f"Assistant: {content[:500]}")
            elif role == "tool" and content:
                name = message.get("name") or "tool"
                lines.append(f"Tool {name}: {content[:300]}")
        if not lines:
            return None
        return "Partial progress before stop:\n" + "\n".join(lines)

    @staticmethod
    def _fallback_final_message(
        agent: "Agent", stop_reason: StopReason
    ) -> str:
        if stop_reason == "no_progress":
            return (
                "MCPeanut stopped after repeated identical tool calls "
                "without making progress."
            )
        return agent._iteration_limit_message()

    @staticmethod
    def _is_last_iteration(iteration: int, max_iterations: int) -> bool:
        return iteration >= max_iterations - 1

    @staticmethod
    def _empty_response_message() -> str:
        return "MCPeanut did not receive a usable response from the model."

    @staticmethod
    def _request_response(agent: "Agent") -> None:
        nudge = "Please provide a response to the user's request."
        messages = agent.conversation.messages
        if messages:
            last = messages[-1]
            if last.get("role") == "user" and last.get("content") == nudge:
                # Repeated empty replies should not stack identical
                # synthetic user turns into the conversation.
                return
        agent.conversation.add_user(nudge)
