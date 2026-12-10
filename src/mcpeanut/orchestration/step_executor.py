from __future__ import annotations

import json

from peanut_core.messages import tool_result_message, user_message
from peanut_mcp import MCPToolResult
from peanut_tools import ToolCall, ToolExecutor, ToolRegistry
from ..config import OrchestrationConfig
from peanut_logging import get_logger
from mcpeanut.console.output import output
from .context import RunContext
from .example_writer import ToolMatcherTrainingWriter
from .models import PlanStep, StepAttempt, StepResult, ToolCallProposal
from .tool_matcher import ToolMatcher
from .validation import validate_tool_call

# ============================================================
# Running one plan step to a result
# ============================================================
#
# One step's whole retry loop: ask the matcher for a call,
# validate it against the tool's schema, execute it, and on
# failure feed a correction back and try again until the step
# succeeds or its budget is spent.
#
# This is separate from the Orchestrator because it is the only
# part that owns a step's growing message history across
# attempts. The Orchestrator above it decides *which* steps run
# and in what order; it never needs to see the conversation a
# single step had with the model to get there.
#


def _escalate_on_repeated_error(
    attempts: "list[StepAttempt]",
    *,
    logger,
    step_id: str,
) -> bool:
    """Report retry-exhaustion as soon as two identical errors align.

    Both the invalid-call and execution-failure paths share this
    escalation: if the last two attempts failed with the exact same
    error message, further retries are unlikely to help, so skip
    straight to exhaustion. The caller breaks its retry loop when
    this returns true.
    """

    if len(attempts) < 2:
        return False

    last_err = attempts[-1].error
    prev_err = attempts[-2].error

    if last_err and prev_err and last_err == prev_err:
        logger.warning(
            "Repeated identical error; accelerating failure.",
            extra={
                "event": "repeated_error_acceleration",
                "step_id": step_id,
                "error": last_err,
            },
        )
        return True

    return False


class StepExecutor:
    """Runs one plan step to a StepResult, with retries."""

    def __init__(
        self,
        *,
        tool_matcher: ToolMatcher,
        tools: ToolRegistry,
        executor: ToolExecutor,
        config: OrchestrationConfig,
        training_example_writer: ToolMatcherTrainingWriter | None = None,
    ) -> None:

        self.tool_matcher = tool_matcher
        self.tools = tools
        self.executor = executor
        self.config = config
        self.training_example_writer = training_example_writer

    def execute(
            self,
            step: PlanStep,
            context: RunContext,
            *,
            user_request: str = "",
    ) -> StepResult:

        logger = get_logger("orchestration.step")

        context_text = context.render_for_step(
            step,
            max_chars=self.config.context_max_chars,
        )

        messages = self.tool_matcher.initial_messages(
            step,
            context_text=context_text,
            user_request=user_request,
        )

        known_tool_names = {tool.name for tool in self.tools}
        attempts: list[StepAttempt] = []

        output.verbosity(1, f"Step '{step.step_id}': {step.description}")
        output.verbosity(3, f"Context for step '{step.step_id}': {context_text}")

        for attempt_number in range(1, self.config.max_step_retries + 2):

            output.verbosity(
                2,
                f"Step '{step.step_id}' attempt {attempt_number}: asking tool matcher..."
            )

            available_tools = tuple(self.tools)

            try:
                raw_call, response_text = self.tool_matcher.propose_with_text(
                    step,
                    available_tools,
                    messages,
                    attempt=attempt_number,
                    available_tool_names=sorted(known_tool_names),
                )

            except Exception as exc:

                # A request-level failure (dropped connection,
                # timeout, backend error) is not a mistake the
                # model made, so it shouldn't cost a permanent
                # failure the way an exhausted retry budget does —
                # every other failure mode in this loop (bad tool
                # name, bad arguments, execution error) is retried
                # the same way. propose() raises before mutating
                # `messages`, so the conversation is untouched and
                # simply retrying is safe.
                error = f"Tool matcher request failed: {exc}"

                logger.warning(
                    "Tool matcher request failed.",
                    extra={
                        "event": "tool_matcher_request_failed",
                        "step_id": step.step_id,
                        "attempt": attempt_number,
                        "error": error,
                    },
                    exc_info=True,
                )

                attempts.append(
                    StepAttempt(
                        attempt_number, None, (), None, error
                    )
                )

                continue

            if self.training_example_writer is not None:
                self.training_example_writer.record(
                    step=step,
                    messages=list(messages),
                    available_tools=available_tools,
                    response=raw_call,
                    attempt=attempt_number,
                )

            # ------------------------------------------------------------
            # No tool call proposed
            # ------------------------------------------------------------
            if raw_call is None:
                # --------------------------------------------------
                # Answered in prose: step complete, no tool needed
                # --------------------------------------------------
                # Not every step needs a tool — "acknowledge the
                # greeting" is the plain case. The matcher asks for
                # a tool call, but when the model instead answers
                # directly, that text is the step's outcome; forcing
                # a tool call here made such steps burn their whole
                # retry budget (and, with an empty registry, demanded
                # one of "the available tools: " — an empty list —
                # three times before failing). Prose completes the
                # step only when the planner marked it requires_tool
                # false, or when no tool could be called anyway;
                # a tool-intended step still gets the correction
                # loop below naming the available tools.
                if response_text.strip() and (
                    not step.requires_tool or not known_tool_names
                ):
                    result = MCPToolResult(
                        content=[{"type": "text", "text": response_text}],
                    )
                    attempts.append(
                        StepAttempt(attempt_number, None, (), result, None)
                    )

                    output.verbosity(
                        1,
                        f"Step '{step.step_id}': answered directly (no tool call).",
                    )

                    logger.info(
                        "Step finished.",
                        extra={
                            "event": "step_result",
                            "step_id": step.step_id,
                            "success": True,
                            "attempts": len(attempts),
                            "final_correct_answer": response_text[:500],
                        },
                    )

                    return StepResult(
                        step=step,
                        success=True,
                        attempts=tuple(attempts),
                        result=result,
                    )

                error = "The model did not propose a tool call."

                logger.warning(
                    "Tool call validation failed.",
                    extra={
                        "event": "tool_call_validation",
                        "step_id": step.step_id,
                        "attempt": attempt_number,
                        "tool_name": None,
                        "validation_result": [error],
                        "valid": False,
                    },
                )

                attempts.append(
                    StepAttempt(
                        attempt_number, None, (error,), None, error
                    )
                )

                # Naming the tools again costs nothing and removes
                # any need for the model to recall them from the
                # native tool schema alone, several turns into a
                # retry loop.
                messages.append(
                    user_message(
                        "Your previous reply was plain text, not a "
                        "tool call. Reply now with a native tool "
                        "call to exactly one of these tools: "
                        f"{', '.join(sorted(known_tool_names))}."
                    )
                )

                continue

            # ------------------------------------------------------------
            # Proposed tool call
            # ------------------------------------------------------------
            proposal = ToolCallProposal(
                name=raw_call.name,
                arguments=raw_call.arguments,
            )

            output.verbosity(
                1,
                f"Step '{step.step_id}': matched tool '{proposal.name}'."
            )
            output.verbosity(2, f"Arguments: {proposal.arguments}")

            tool_def = self.tools.get(proposal.name)

            validation_errors = validate_tool_call(
                proposal,
                known_tool_names=known_tool_names,
                input_schema=(tool_def.input_schema if tool_def else None),
            )

            logger.info(
                "Tool call validated." if not validation_errors else "Tool call validation failed.",
                extra={
                    "event": "tool_call_validation",
                    "step_id": step.step_id,
                    "attempt": attempt_number,
                    "tool_name": proposal.name,
                    "validation_result": validation_errors,
                    "valid": not validation_errors,
                },
            )

            # ------------------------------------------------------------
            # Validation failed
            # ------------------------------------------------------------
            if validation_errors:
                output.verbosity(
                    1,
                    f"Step '{step.step_id}': invalid: {'; '.join(validation_errors)}"
                )

                attempts.append(
                    StepAttempt(
                        attempt_number,
                        proposal,
                        tuple(validation_errors),
                        None,
                        "; ".join(validation_errors),
                    )
                )

                # A tool call was proposed (raw_call is not None
                # here), so its tool_calls entry needs an
                # answering tool message, not a bare user message
                # — otherwise the conversation is malformed for
                # any provider that enforces that pairing.
                #
                # When the tool itself is known (the failure is in
                # its arguments, not its name — an unknown-tool
                # error already names every available tool via
                # validate_tool_call's own message), restate its
                # schema inline. The model saw it once via native
                # tool-calling before the first attempt; repeating
                # it in-context is cheap insurance against losing
                # track of it partway through a retry loop.
                schema_note = ""

                if tool_def is not None:
                    schema_note = (
                        f" {proposal.name}'s expected schema: "
                        f"{json.dumps(tool_def.input_schema, ensure_ascii=False)}."
                    )

                # Escalate faster on repeated identical errors.
                if _escalate_on_repeated_error(
                    attempts,
                    logger=logger,
                    step_id=step.step_id,
                ):
                    # Skip remaining retries; proceed to exhaustion.
                    break

                messages.append(
                    tool_result_message(
                        "That tool call was invalid: "
                        f"{'; '.join(validation_errors)}. "
                        "Call an appropriate tool again, correcting these "
                        f"issues.{schema_note}",
                        tool_call_id=raw_call.id,
                        name=raw_call.name,
                    )
                )

                continue

            # ------------------------------------------------------------
            # Execute tool
            # ------------------------------------------------------------
            tool_call = ToolCall(
                name=proposal.name,
                arguments=proposal.arguments,
            )

            result = self.executor.execute(tool_call)

            output.verbosity(
                2,
                f"Result ({len(result.text)} char(s)): {result.text}"
            )
            output.verbosity(3, f"Result metadata: {result.metadata}")

            logger.info(
                "Tool executed for step.",
                extra={
                    "event": "step_executed",
                    "step_id": step.step_id,
                    "attempt": attempt_number,
                    "tool_name": tool_call.name,
                    "arguments": tool_call.arguments,
                    "is_error": result.is_error,
                    "output_summary": result.text[:200],
                },
            )

            # ------------------------------------------------------------
            # Execution error
            # ------------------------------------------------------------
            if result.is_error:
                output.verbosity(
                    1,
                    f"Step '{step.step_id}': failed: {result.error_message or ''}"
                )

                attempts.append(
                    StepAttempt(
                        attempt_number,
                        proposal,
                        (),
                        result,
                        result.error_message,
                    )
                )

                # Escalate faster on repeated identical errors.
                if _escalate_on_repeated_error(
                    attempts,
                    logger=logger,
                    step_id=step.step_id,
                ):
                    break

                messages.append(
                    tool_result_message(
                        "That tool call executed but failed: "
                        f"{result.error_message}. Try a different approach.",
                        tool_call_id=raw_call.id,
                        name=raw_call.name,
                    )
                )

                continue

            # ------------------------------------------------------------
            # Success
            # ------------------------------------------------------------
            attempts.append(
                StepAttempt(
                    attempt_number, proposal, (), result, None
                )
            )

            output.verbosity(1, f"Step '{step.step_id}' succeeded.")

            logger.info(
                "Step finished.",
                extra={
                    "event": "step_result",
                    "step_id": step.step_id,
                    "success": True,
                    "attempts": len(attempts),
                    "final_correct_answer": result.text[:500],
                },
            )

            return StepResult(
                step=step,
                success=True,
                attempts=tuple(attempts),
                result=result,
            )

        # ------------------------------------------------------------
        # Retry budget exhausted
        # ------------------------------------------------------------
        output.verbosity(
            1,
            f"Step '{step.step_id}' exhausted its retry budget ({len(attempts)} attempt(s))."
        )

        logger.error(
            "Step finished.",
            extra={
                "event": "step_result",
                "step_id": step.step_id,
                "success": False,
                "attempts": len(attempts),
                "final_correct_answer": "",
            },
        )

        logger.error(
            "Step exhausted its retry budget.",
            extra={
                "event": "circuit_breaker_tripped",
                "step_id": step.step_id,
                "attempts": len(attempts),
            },
        )

        return StepResult(
            step=step,
            success=False,
            attempts=tuple(attempts),
            result=attempts[-1].result if attempts else None,
        )
