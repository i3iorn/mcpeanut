from __future__ import annotations

import json
import re

from peanut_core.messages import tool_result_message, user_message
from peanut_mcp import MCPToolResult
from peanut_tools import ToolCall, ToolExecutor, ToolRegistry
from ..config import OrchestrationConfig
from peanut_logging import get_logger, get_run_id
from mcpeanut.console.output import output
from mcpeanut.loop_policy import has_repeated_error
from mcpeanut.tool_policy import ToolPolicy
from .context import RunContext
from .example_writer import (
    ToolMatcherTrainingWriter,
    tool_schema_fingerprints,
)
from .models import PlanStep, StepAttempt, StepResult, ToolCallProposal
from .tool_matcher import ToolMatcher
from .validation import coerce_arguments, validate_tool_call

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

    if has_repeated_error(
        [attempt.error for attempt in attempts], limit=2
    ):
        logger.warning(
            "Repeated identical error; accelerating failure.",
            extra={
                "event": "repeated_error_acceleration",
                "step_id": step_id,
                "error": attempts[-1].error,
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
        lessons=None,
        tool_policy: ToolPolicy | None = None,
    ) -> None:

        self.tool_matcher = tool_matcher
        self.tools = tools
        self.executor = executor
        self.config = config
        self.training_example_writer = training_example_writer
        self.lessons = lessons
        self.tool_policy = tool_policy or ToolPolicy()

    def _record_lesson(
        self,
        step_id: str,
        error: str | None,
        *,
        proposal=None,
        available_tools=(),
        error_type: str = "",
    ) -> None:
        if self.lessons is None or not error:
            return
        try:
            provider_name, model_name, _ = self._provider_snapshot()
            tool_name = (
                str(getattr(proposal, "name", "") or "")
                if proposal is not None
                else ""
            )
            tools_fingerprint = ""
            tool_schema_hash = ""
            if available_tools:
                tools_fingerprint, schema_hashes = tool_schema_fingerprints(
                    tuple(available_tools)
                )
                if tool_name:
                    tool_schema_hash = schema_hashes.get(tool_name, "")
            self.lessons.record(
                error,
                f"Step {step_id}: {error}",
                source="tool_matcher",
                role="planner",
                tool_name=tool_name,
                tool_schema_hash=tool_schema_hash,
                tools_fingerprint=tools_fingerprint,
                run_id=get_run_id(),
                provider=provider_name,
                model=model_name,
                error_type=error_type,
            )
        except Exception:  # pragma: no cover - best-effort memory
            pass

    def _provider_snapshot(self) -> tuple[str, str, dict]:
        """Best-effort provider/model/config snapshot for capture rows."""

        provider = getattr(self.tool_matcher, "provider", None)
        provider_name = ""
        model_name = ""
        config_dict: dict = {}

        if provider is not None:
            provider_name = str(
                getattr(provider, "provider_name", "") or ""
            )
            try:
                model_name = str(getattr(provider, "model", "") or "")
            except Exception:
                model_name = ""
            try:
                settings = getattr(provider, "config", None)
                if settings is not None:
                    for field_name in (
                        "context_length",
                        "max_output_tokens",
                        "temperature",
                    ):
                        value = getattr(settings, field_name, None)
                        if value is not None:
                            config_dict[field_name] = value
            except Exception:
                config_dict = {}

        return provider_name, model_name, config_dict

    def _available_tools(
        self, step: PlanStep, user_request: str
    ) -> tuple:
        """Tools offered to the tool matcher for this step.

        Honours an optional per-role allowlist from mcpeanut.yaml and,
        when the registry is larger than ``matcher_tool_limit``, narrows
        it to the most relevant tools by keyword overlap so small
        matcher models are not flooded with the whole MCP catalog.
        """

        tools = tuple(self.tools)

        try:
            role = self.config.role("tool_matcher")
        except KeyError:
            role = None
        if role is not None and role.tools:
            allowed = set(role.tools)
            tools = tuple(tool for tool in tools if tool.name in allowed)

        tools = self.tool_policy.filter_tools(tools)

        limit = getattr(self.config, "matcher_tool_limit", None)
        if limit and len(tools) > limit:
            text = f"{step.description} {user_request}"
            terms = {
                token
                for token in re.findall(r"[A-Za-z0-9_]{3,}", text.lower())
            }
            scored = []
            for index, tool in enumerate(tools):
                haystack = (
                    f"{tool.name} {getattr(tool, 'description', '')}".lower()
                )
                score = sum(1 for term in terms if term in haystack)
                scored.append((-score, index, tool))
            scored.sort(key=lambda item: (item[0], item[1]))
            tools = tuple(tool for _score, _index, tool in scored[:limit])

        return tools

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

        known_tool_names = {tool.name for tool in self._available_tools(
            step, user_request
        )}
        attempts: list[StepAttempt] = []

        provider_name, model_name, provider_config = self._provider_snapshot()

        def capture_attempt(
            *,
            turn_messages,
            available_tools,
            response,
            response_text,
            attempt_number,
            proposal=None,
            coercions=(),
            validation_errors=(),
            execution=None,
            outcome,
            step_success=False,
            verified_positive=False,
            error=None,
        ) -> None:
            """Persist one attempt with full provenance/outcome metadata."""

            if self.training_example_writer is None:
                return
            try:
                self.training_example_writer.record(
                    step=step,
                    messages=list(turn_messages),
                    available_tools=available_tools,
                    response=response,
                    attempt=attempt_number,
                    run_id=get_run_id(),
                    step_id=step.step_id,
                    response_text=response_text,
                    conversation=list(turn_messages),
                    parsed_call=response,
                    executed_call=proposal,
                    coercions=list(coercions),
                    validation_errors=list(validation_errors),
                    execution=execution or {},
                    outcome=outcome,
                    step_success=step_success,
                    verified_positive=verified_positive,
                    error=error,
                    provider=provider_name,
                    model=model_name,
                    provider_config=provider_config,
                )
            except Exception:  # pragma: no cover - capture must never break a run
                logger.warning(
                    "Failed to record training attempt.",
                    extra={
                        "event": "training_example_record_failed",
                        "step_id": step.step_id,
                        "attempt": attempt_number,
                    },
                    exc_info=True,
                )

        output.verbosity(1, f"Step '{step.step_id}': {step.description}")
        output.verbosity(3, f"Context for step '{step.step_id}': {context_text}")

        available_tools = ()
        lesson_recorded = False

        for attempt_number in range(1, self.config.max_step_retries + 2):

            output.verbosity(
                2,
                f"Step '{step.step_id}' attempt {attempt_number}: asking tool matcher..."
            )

            available_tools = self._available_tools(step, user_request)
            attempt_messages = list(messages)
            coercions: list[str] = []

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

                capture_attempt(
                    turn_messages=attempt_messages,
                    available_tools=available_tools,
                    response=None,
                    response_text=None,
                    attempt_number=attempt_number,
                    execution={
                        "attempted": False,
                        "success": False,
                        "is_error": True,
                        "error": error,
                    },
                    outcome="request_failed",
                    error=error,
                )

                attempts.append(
                    StepAttempt(
                        attempt_number, None, (), None, error
                    )
                )

                continue

            # Snapshot the conversation before any correction is
            # appended, so provenance shows exactly what the model
            # saw when it produced this reply.
            turn_messages = list(messages)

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

                    capture_attempt(
                        turn_messages=turn_messages,
                        available_tools=available_tools,
                        response=None,
                        response_text=response_text,
                        attempt_number=attempt_number,
                        execution={
                            "attempted": False,
                            "success": True,
                            "is_error": False,
                            "error": None,
                            "result_preview": response_text[:1000],
                        },
                        outcome="direct_answer",
                        step_success=True,
                        verified_positive=False,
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

                capture_attempt(
                    turn_messages=turn_messages,
                    available_tools=available_tools,
                    response=None,
                    response_text=response_text,
                    attempt_number=attempt_number,
                    validation_errors=(error,),
                    execution={
                        "attempted": False,
                        "success": False,
                        "is_error": False,
                        "error": None,
                    },
                    outcome="no_tool_call",
                    error=error,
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
            tool_def = self.tools.get(proposal.name)

            # Small models frequently emit "20"/"true"/JSON-string args
            # for typed fields; normalize common drift before validation
            # so a semantically-correct call doesn't burn a retry.
            if tool_def is not None and isinstance(proposal.arguments, dict):
                normalized, attempt_coercions = coerce_arguments(
                    tool_def.input_schema or {},
                    proposal.arguments,
                )
                coercions.extend(attempt_coercions)
                if attempt_coercions:
                    proposal = ToolCallProposal(
                        name=proposal.name,
                        arguments=normalized,
                    )
                    logger.info(
                        "Coerced tool arguments to schema types.",
                        extra={
                            "event": "tool_arguments_coerced",
                            "step_id": step.step_id,
                            "attempt": attempt_number,
                            "tool_name": proposal.name,
                            "coercions": attempt_coercions,
                        },
                    )

            output.verbosity(
                1,
                f"Step '{step.step_id}': matched tool '{proposal.name}'."
            )
            output.verbosity(2, f"Arguments: {proposal.arguments}")

            policy_denial = self.tool_policy.denial_reason(
                proposal.name, tool_def
            )
            if (
                policy_denial is None
                and self.tool_policy.requires_approval(tool_def)
            ):
                policy_denial = (
                    f"Tool '{proposal.name}' is mutating and requires "
                    "explicit approval; approval was not granted."
                )
            if policy_denial is not None:
                validation_errors = [policy_denial]
                logger.warning(
                    "Tool call blocked by shared tool policy.",
                    extra={
                        "event": "tool_policy_denied",
                        "step_id": step.step_id,
                        "attempt": attempt_number,
                        "tool_name": proposal.name,
                        "reason": policy_denial,
                    },
                )
            else:
                validation_errors = validate_tool_call(
                    proposal,
                    known_tool_names=known_tool_names,
                    input_schema=(
                        tool_def.input_schema if tool_def else None
                    ),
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

                capture_attempt(
                    turn_messages=turn_messages,
                    available_tools=available_tools,
                    response=raw_call,
                    response_text=response_text,
                    attempt_number=attempt_number,
                    proposal=proposal,
                    coercions=coercions,
                    validation_errors=validation_errors,
                    execution={
                        "attempted": False,
                        "success": False,
                        "is_error": False,
                        "error": None,
                    },
                    outcome="validation_failed",
                    error="; ".join(validation_errors),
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
                    self._record_lesson(
                        step.step_id,
                        attempts[-1].error,
                        proposal=proposal,
                        available_tools=available_tools,
                        error_type="validation",
                    )
                    lesson_recorded = True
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

                capture_attempt(
                    turn_messages=turn_messages,
                    available_tools=available_tools,
                    response=raw_call,
                    response_text=response_text,
                    attempt_number=attempt_number,
                    proposal=proposal,
                    coercions=coercions,
                    execution={
                        "attempted": True,
                        "success": False,
                        "is_error": True,
                        "error": result.error_message,
                        "result_preview": result.text[:1000],
                        "result_chars": len(result.text),
                    },
                    outcome="execution_failed",
                    error=result.error_message,
                )

                # Escalate faster on repeated identical errors.
                if _escalate_on_repeated_error(
                    attempts,
                    logger=logger,
                    step_id=step.step_id,
                ):
                    self._record_lesson(
                        step.step_id,
                        attempts[-1].error,
                        proposal=proposal,
                        available_tools=available_tools,
                        error_type="execution",
                    )
                    lesson_recorded = True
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

            capture_attempt(
                turn_messages=turn_messages,
                available_tools=available_tools,
                response=raw_call,
                response_text=response_text,
                attempt_number=attempt_number,
                proposal=proposal,
                coercions=coercions,
                execution={
                    "attempted": True,
                    "success": True,
                    "is_error": False,
                    "error": None,
                    "result_preview": result.text[:1000],
                    "result_chars": len(result.text),
                    "metadata": result.metadata,
                },
                outcome="accepted",
                step_success=True,
                verified_positive=True,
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
        if attempts and not lesson_recorded:
            last_attempt = attempts[-1]
            self._record_lesson(
                step.step_id,
                last_attempt.error or "retry budget exhausted",
                proposal=last_attempt.proposal,
                available_tools=available_tools,
                error_type="exhausted",
            )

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
