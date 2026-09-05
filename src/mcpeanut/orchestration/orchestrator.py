from __future__ import annotations

import json

from ..agent.messages import tool_result_message, user_message
from ..agent.providers import ModelSettings, create_provider
from ..agent.runtime_context import with_runtime_context
from ..agent.tools import ToolCall, ToolExecutor, ToolRegistry
from ..logging import get_logger, get_run_id, run_context
from ..mcp_client.tool_caller import MCPToolCaller
from ..config import DEFAULT_PROVIDER, OrchestrationConfig
from .context import RunContext
from .models import (
    CircuitBreakerTripped,
    OrchestrationResult,
    Plan,
    PlanningError,
    PlanStep,
    StepAttempt,
    StepResult,
    ToolCallProposal,
)
from .planner import Planner
from .tool_matcher import ToolMatcher
from .validation import validate_tool_call
from .parallel import run_parallel
from .example_writer import ToolMatcherTrainingWriter
from ..presentation import output

_logger = get_logger("orchestrator")

_SYNTHESIZER_SYSTEM_PROMPT = (
    "You write the final answer to the user based only on the "
    "completed step results below. Be concise and do not invent "
    "information that isn't in the step results."
)

class Orchestrator:
    """
    Runs the full multi-model pipeline described in the
    implementation plan: plan -> validate -> (parallel) match
    tool -> validate -> execute -> validate output -> retry /
    escalate -> synthesize a final answer.
    """

    def __init__(
        self,
        *,
        default_model: str,
        mcp: MCPToolCaller,
        tools: ToolRegistry,
        config: OrchestrationConfig,
        provider: str = DEFAULT_PROVIDER,
        context_length: int | None = None,
        training_examples_path: str | None = None,
    ) -> None:

        self.tools = tools
        self.config = config
        self.provider = provider

        self.training_example_writer = (
            ToolMatcherTrainingWriter(training_examples_path)
            if training_examples_path
            else None
        )

        # All three stages run on the same provider; only the
        # model and token budgets differ per role.
        self.planner_client = create_provider(
            provider,
            ModelSettings(
                model=config.resolved_planner_model(default_model),
                context_length=(
                    context_length or config.planner_context_length
                ),
                max_output_tokens=config.planner_max_output_tokens,
            ),
        )

        self.tool_matcher_client = create_provider(
            provider,
            ModelSettings(
                model=config.resolved_tool_matcher_model(default_model),
                context_length=(
                    context_length or config.tool_matcher_context_length
                ),
                max_output_tokens=config.tool_matcher_max_output_tokens,
            ),
        )

        self.synthesizer_client = create_provider(
            provider,
            ModelSettings(
                model=config.resolved_synthesizer_model(default_model),
                context_length=(
                    context_length or config.synthesizer_context_length
                ),
                max_output_tokens=config.synthesizer_max_output_tokens,
            ),
        )

        self.planner = Planner(
            self.planner_client, config
        )
        self.tool_matcher = ToolMatcher(
            self.tool_matcher_client
        )
        self.executor = ToolExecutor(mcp=mcp, registry=tools)

    # ========================================================
    # Public API
    # ========================================================
    def run(
        self, prompt: str, *, session_context: str | None = None
    ) -> OrchestrationResult:
        logger = get_logger("orchestration")

        # One Orchestrator instance serves every prompt in an
        # interactive session, but the "don't repeat a known
        # failure" guard on the executor is meant to bound a
        # single request, not the process lifetime — otherwise a
        # tool failure in one unrelated conversation silently and
        # permanently blocks retrying that same call later.
        self.executor.reset_failure_memory()

        with run_context() as run_id:

            logger.info(
                "Orchestration run started.",
                extra={"event": "run_started", "prompt": prompt}
            )

            replans_used = 0
            context = RunContext()
            plan: Plan | None = None

            # Each replan produces a fresh Plan whose step ids are
            # not namespaced against earlier attempts, so a revised
            # plan can legally reuse an id an abandoned one already
            # used. Tagging every record with the plan attempt it
            # came from keeps `context` (which accumulates across
            # every attempt, unlike the per-attempt plan_context
            # below) from silently overwriting an earlier attempt's
            # result under a reused id.
            current_generation = 0

            output.verbosity(1, "Planning...")

            try:
                plan = self.planner.plan(
                    prompt, self.tools, session_context=session_context
                )
            except PlanningError as exc:
                output.verbosity(1, f"Planning failed: {exc}")

                logger.info(
                    "Orchestration run completed.",
                    extra={
                        "event": "run_completed",
                        "success": False,
                        "replans_used": replans_used,
                        "step_count": 0,
                    },
                )

                return OrchestrationResult(
                    success=False,
                    answer=f"Unable to plan a response: {exc}",
                    plan=None,
                    run_id=run_id,
                )

            output.verbosity(1, f"Plan created: {len(plan.steps)} step(s).")
            output.verbosity(1, "Step ids: " + ", ".join([step.step_id for step in plan.steps]))

            for step in plan.steps:
                output.verbosity(2, f"Step '{step.step_id}': {step.description}")
                output.verbosity(3, f"Step '{step.step_id}' depends_on: {list(step.depends_on)}")

            while True:

                plan_context = RunContext()

                try:
                    self._run_plan_to_completion(
                        plan, plan_context, user_request=prompt
                    )

                except CircuitBreakerTripped as exc:

                    for step_result in plan_context.all_results():
                        context.record(step_result, generation=current_generation)

                    output.verbosity(
                        1,
                        f"Step '{exc.step.step_id}' failed after {len(exc.attempts)} attempt(s)."
                    )

                    if replans_used >= self.config.max_replans:
                        output.verbosity(1, "Replan budget exhausted; aborting.")

                        logger.error(
                            "Replan budget exhausted; aborting the run.",
                            extra={
                                "event": "escalation_exhausted",
                                "step_id": exc.step.step_id,
                            },
                        )

                        logger.info(
                            "Orchestration run completed.",
                            extra={
                                "event": "run_completed",
                                "success": False,
                                "replans_used": replans_used,
                                "step_count": len(plan.steps),
                            },
                        )

                        return OrchestrationResult(
                            success=False,
                            answer=(
                                "The request could not be completed: "
                                f"step '{exc.step.step_id}' "
                                f"({exc.step.description!r}) kept failing "
                                f"after {len(exc.attempts)} attempt(s)."
                            ),
                            plan=plan,
                            step_results=context.all_results(),
                            replans_used=replans_used,
                            run_id=run_id,
                        )

                    replans_used += 1

                    failure_context = _build_replan_context(
                        exc,
                        context,
                        max_chars=self.config.context_max_chars,
                    )

                    output.verbosity(
                        1,
                        f"Escalating to planner (replan {replans_used}/{self.config.max_replans})."
                    )
                    output.verbosity(1, f"Failure context: {failure_context}")

                    logger.warning(
                        "Escalating to planner after a step failure.",
                        extra={
                            "event": "escalation",
                            "step_id": exc.step.step_id,
                            "replan_number": replans_used,
                            "reason": failure_context,
                        },
                    )

                    try:
                        plan = self.planner.replan(
                            prompt,
                            self.tools,
                            failure_context=failure_context,
                            session_context=session_context,
                        )
                    except PlanningError as replan_exc:

                        output.verbosity(1, f"Replanning failed: {replan_exc}")

                        logger.info(
                            "Orchestration run completed.",
                            extra={
                                "event": "run_completed",
                                "success": False,
                                "replans_used": replans_used,
                                "step_count": 0,
                            },
                        )

                        return OrchestrationResult(
                            success=False,
                            answer=(
                                "The request could not be completed and "
                                f"replanning failed: {replan_exc}"
                            ),
                            plan=plan,
                            step_results=context.all_results(),
                            replans_used=replans_used,
                            run_id=run_id,
                        )

                    current_generation += 1

                    output.verbosity(1, f"Revised plan created: {len(plan.steps)} step(s).")

                    continue

                for step_result in plan_context.all_results():
                    context.record(step_result, generation=current_generation)

                break

            output.verbosity(1, "Synthesizing final answer...")

            answer = self._synthesize_answer(
                prompt, plan, context, generation=current_generation
            )

            output.verbosity(1, "Run completed successfully.")

            logger.info(
                "Orchestration run completed.",
                extra={
                    "event": "run_completed",
                    "success": True,
                    "replans_used": replans_used,
                    "step_count": len(plan.steps),
                },
            )

            return OrchestrationResult(
                success=True,
                answer=answer,
                plan=plan,
                step_results=context.all_results(),
                replans_used=replans_used,
                run_id=get_run_id(),
            )

    # ========================================================
    # Plan execution
    # ========================================================

    def _run_plan_to_completion(
        self,
        plan: Plan,
        context: RunContext,
        *,
        user_request: str = "",
    ) -> None:
        """
        Run every step of `plan` to completion, dispatching
        independent (dependency-satisfied) steps concurrently
        each round (Part 2.7).

        Raises CircuitBreakerTripped if any step exhausts its
        retry budget.
        """

        remaining = {
            step.step_id: step
            for step in plan.steps
            if not context.is_complete(step.step_id)
        }

        while remaining:

            ready = [
                step
                for step in remaining.values()
                if all(
                    context.is_complete(dep)
                    for dep in step.depends_on
                )
            ]

            if not ready:
                # Shouldn't happen: Plan.from_raw rejects cycles
                # and unknown dependencies. Guard against an
                # infinite loop anyway.
                raise PlanningError(
                    "No runnable steps remain, but the plan is "
                    "not complete — this indicates an unresolved "
                    "dependency."
                )

            output.verbosity(1,
                f"Running {len(ready)} step(s): "
                + ", ".join([step.step_id for step in ready])
            )

            results = run_parallel(
                ready,
                lambda step: self._execute_step(
                    step, context, user_request=user_request
                ),
                max_workers=self.config.parallel_workers,
            )

            # Record every result from this round first, so a
            # failure elsewhere in the same batch never discards
            # a sibling step's successful output.
            for step, result in zip(ready, results):
                context.record(result)
                del remaining[step.step_id]

            for step, result in zip(ready, results):
                if not result.success:
                    raise CircuitBreakerTripped(
                        step, list(result.attempts)
                    )

    def _execute_step(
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
                raw_call = self.tool_matcher.propose(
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
                        "You must call one of the available tools: "
                        f"{', '.join(sorted(known_tool_names))}. Try again."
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

    # ========================================================
    # Answer synthesis
    # ========================================================

    def _synthesize_answer(
        self,
        prompt: str,
        plan: Plan,
        context: RunContext,
        *,
        generation: int,
    ) -> str:
        """Compose a final natural-language answer from step results.

        `generation` selects the plan attempt `plan` belongs to —
        needed because `context` accumulates every attempt, and a
        revised plan can reuse an id an earlier, abandoned attempt
        already used (see RunContext).
        """

        step_summaries = []

        for step in plan.steps:

            result = context.result_for(step.step_id, generation=generation)

            if result is None:
                continue

            step_summaries.append(
                f"- {step.description}: {result.text.strip() or '(no output)'}"
            )

        messages = [
            user_message(
                f"User request: {prompt}\n\n"
                "Completed steps:\n" + "\n".join(step_summaries)
            ),
        ]

        output.verbosity(2,
            f"Synthesizing from {len(step_summaries)} step result(s)."
        )
        output.verbosity(3,
            f"Synthesis prompt: {messages[-1]['content']}"
        )

        answer = ""

        try:
            response = self.synthesizer_client.chat(
                messages=messages,
                tools=(),
                system=with_runtime_context(_SYNTHESIZER_SYSTEM_PROMPT),
            )

            output.verbosity(3,
                f"Synthesizer response: {response.content}"
            )

            answer = response.content.strip()

        except Exception as exc:

            # Every step already succeeded by the time we get
            # here; losing that because the final write-up call
            # happened to fail would report a working run as a
            # crash. Fall back to the raw step summaries the same
            # way an empty synthesizer reply already does below.
            output.verbosity(1, f"Synthesis failed: {exc}")

            _logger.warning(
                "Synthesizer request failed; falling back to "
                "step summaries.",
                extra={
                    "event": "synthesizer_request_failed",
                    "error": str(exc),
                },
                exc_info=True,
            )

        if answer:
            return answer

        return "\n".join(step_summaries) or (
            "The request completed but produced no output."
        )


def _build_replan_context(
    exc: CircuitBreakerTripped,
    context: RunContext,
    *,
    max_chars: int,
) -> str:
    """
    Summarize a tripped step for the planner's replan prompt.

    Two things the previous single-line version threw away, both
    of which matter to a model trying to avoid repeating the same
    mistake: every attempt's error (not just the last one — a step
    that tried the wrong tool, then bad arguments, then hit a real
    execution error looks very different from one that failed the
    same way three times), and the output of steps that already
    succeeded (by the time a CircuitBreakerTripped is raised,
    `context` already holds every result from the failed round —
    see _run_plan_to_completion). Without the latter, replanning
    is blind to confirmed-good work and may redo it or contradict
    it.
    """

    lines: list[str] = []

    completed = [result for result in context.all_results() if result.success]

    if completed:

        lines.append("Already completed successfully:")

        for result in completed:

            text = result.text.strip()

            if len(text) > max_chars:
                text = text[:max_chars] + "... (truncated)"

            lines.append(
                f"- {result.step.description}: {text or '(no output)'}"
            )

        lines.append("")

    lines.append(
        f"Step '{exc.step.step_id}' ({exc.step.description!r}) failed "
        f"after {len(exc.attempts)} attempt(s):"
    )

    if exc.attempts:

        for attempt in exc.attempts:
            reason = attempt.error or "unknown error"
            lines.append(f"  Attempt {attempt.attempt_number}: {reason}")

    else:
        lines.append("  (no attempts were recorded)")

    return "\n".join(lines)
