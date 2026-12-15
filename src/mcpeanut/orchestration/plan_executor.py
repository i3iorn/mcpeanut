from __future__ import annotations

from collections.abc import Callable, Sequence

from peanut_tools import ToolCall, ToolExecutor, ToolRegistry
from peanut_mcp import MCPToolResult
from ..config import OrchestrationConfig
from mcpeanut.tool_policy import ToolPolicy
from mcpeanut.console.output import output
from peanut_core.stop import StopRequest

from .context import RunContext
from .models import (
    CircuitBreakerTripped,
    OrchestrationResult,
    Plan,
    PlanStep,
    PlanningError,
    StepResult,
)
from .parallel import run_parallel
from .planner import Planner
from .replan import build_replan_context
from .step_executor import StepExecutor
from .synthesizer import Synthesizer


def ready_steps(
    remaining: dict[str, object],
    context: RunContext,
) -> list:
    return [
        step
        for step in remaining.values()
        if all(
            context.is_complete(dependency)
            for dependency in step.depends_on
        )
    ]


def record_round_results(
    steps: list,
    results: list,
    remaining: dict,
    context: RunContext,
) -> None:
    """
    Record the complete batch before inspecting failures.

    This ensures successful sibling results aren't lost when
    another step in the same parallel batch fails. Steps that
    were never dispatched (their slot came back None after a
    mid-batch stop) are left in `remaining`.
    """
    for step, result in zip(steps, results):
        if result is None:
            continue

        context.record(result)
        del remaining[step.step_id]


def partial_answer_text(context: RunContext) -> str:
    """A plain-text summary of the steps completed before a stop.

    Deliberately not a synthesizer call: rendering completed step
    outputs locally is instant and costs no tokens, which is the
    point of showing a partial answer at all.
    """

    results = context.all_results()

    if not results:
        return ""

    lines = ["Partially completed before the stop:"]

    for result in results:
        status = "succeeded" if result.success else "failed"
        detail = result.text if result.success and result.text else ""
        lines.append(f"- Step '{result.step.step_id}' {status}: {detail}".rstrip())

    return "\n".join(lines)


def merge_results(
    *,
    target: RunContext,
    source: RunContext,
    generation: int,
) -> None:
    for result in source.all_results():
        target.record(
            result,
            generation=generation,
        )


def display_plan(plan: Plan) -> None:
    output.verbosity(
        1,
        f"Plan created: {len(plan.steps)} step(s).",
    )

    output.verbosity(
        1,
        "Step ids: "
        + ", ".join(step.step_id for step in plan.steps),
    )

    for step in plan.steps:
        output.verbosity(
            2,
            f"Step '{step.step_id}': {step.description}",
        )
        output.verbosity(
            3,
            f"Step '{step.step_id}' depends_on: "
            f"{list(step.depends_on)}",
        )


def log_run_completed(
    logger,
    *,
    success: bool,
    replans_used: int,
    step_count: int,
) -> None:
    logger.info(
        "Orchestration run completed.",
        extra={
            "event": "run_completed",
            "success": success,
            "replans_used": replans_used,
            "step_count": step_count,
        },
    )


class PlanExecutor:
    """
    Executes a plan: dependency-ordered parallel step execution,
    the circuit-breaker replan loop, and the direct single-tool
    shortcut. The Orchestrator coordinates planning, gatekeeping,
    and synthesis around it.
    """

    def __init__(
        self,
        *,
        planner: Planner,
        step_executor: StepExecutor,
        executor: ToolExecutor,
        synthesizer: Synthesizer,
        tools: ToolRegistry,
        config: OrchestrationConfig,
        tool_policy: ToolPolicy | None = None,
    ) -> None:
        self.planner = planner
        self.step_executor = step_executor
        self.executor = executor
        self.synthesizer = synthesizer
        self.tools = tools
        self.config = config
        self.tool_policy = tool_policy or ToolPolicy()

    # ========================================================
    # Replanning
    # ========================================================

    def replan_after_failure(
        self,
        *,
        prompt: str,
        plan: Plan,
        context: RunContext,
        exception: CircuitBreakerTripped,
        replans_used: int,
        session_context: str | Sequence[tuple[str, str]] | None,
        logger,
    ) -> Plan:
        failure_context = build_replan_context(
            exception,
            context,
            max_chars=self.config.context_max_chars,
        )

        output.verbosity(
            1,
            f"Escalating to planner "
            f"(replan {replans_used}/{self.config.max_replans}).",
        )
        output.verbosity(1, f"Failure context: {failure_context}")

        logger.warning(
            "Escalating to planner after a step failure.",
            extra={
                "event": "escalation",
                "step_id": exception.step.step_id,
                "replan_number": replans_used,
                "reason": failure_context,
            },
        )

        revised_plan = self.planner.replan(
            prompt,
            self.tools,
            failure_context=failure_context,
            session_context=session_context,
        )

        output.verbosity(
            1,
            f"Revised plan created: {len(revised_plan.steps)} step(s).",
        )

        return revised_plan

    # ========================================================
    # Plan execution
    # ========================================================

    def execute_plan_loop(
        self,
        *,
        prompt: str,
        plan: Plan,
        context: RunContext,
        replans_used: int,
        generation: int,
        session_context: str | Sequence[tuple[str, str]] | None,
        run_id: str,
        logger,
        stop: StopRequest | None = None,
    ) -> tuple[Plan, RunContext, int, int, OrchestrationResult | None]:
        """Run `plan` to completion, replanning on CircuitBreakerTripped
        until it succeeds or returns a terminal failure result."""

        while True:
            if stop is not None and stop.requested:
                return (
                    plan,
                    context,
                    replans_used,
                    generation,
                    self.stopped_result(
                        plan=plan,
                        context=context,
                        replans_used=replans_used,
                        run_id=run_id,
                    ),
                )

            plan_context = RunContext()

            try:
                self.run_plan_to_completion(
                    plan,
                    plan_context,
                    user_request=prompt,
                    stop=stop,
                )
            except CircuitBreakerTripped as exc:
                merge_results(
                    target=context,
                    source=plan_context,
                    generation=generation,
                )

                if stop is not None and stop.requested:
                    return (
                        plan,
                        context,
                        replans_used,
                        generation,
                        self.stopped_result(
                            plan=plan,
                            context=context,
                            replans_used=replans_used,
                            run_id=run_id,
                        ),
                    )

                output.verbosity(
                    1,
                    f"Step '{exc.step.step_id}' failed after "
                    f"{len(exc.attempts)} attempt(s).",
                )

                if replans_used >= self.config.max_replans:
                    return (
                        plan,
                        context,
                        replans_used,
                        generation,
                        self.replan_budget_exhausted(
                            plan=plan,
                            context=context,
                            exception=exc,
                            replans_used=replans_used,
                            run_id=run_id,
                            logger=logger,
                        ),
                    )

                replans_used += 1

                try:
                    plan = self.replan_after_failure(
                        prompt=prompt,
                        plan=plan,
                        context=context,
                        exception=exc,
                        replans_used=replans_used,
                        session_context=session_context,
                        logger=logger,
                    )
                except PlanningError as replan_exc:
                    return (
                        plan,
                        context,
                        replans_used,
                        generation,
                        self.replanning_failed(
                            plan=plan,
                            context=context,
                            exception=replan_exc,
                            replans_used=replans_used,
                            run_id=run_id,
                            logger=logger,
                        ),
                    )

                generation += 1
                continue

            merge_results(
                target=context,
                source=plan_context,
                generation=generation,
            )
            return plan, context, replans_used, generation, None

    def run_plan_to_completion(
        self,
        plan: Plan,
        context: RunContext,
        *,
        user_request: str = "",
        stop: StopRequest | None = None,
    ) -> None:
        """
        Execute all steps in a plan.

        Independent dependency-satisfied steps are dispatched
        concurrently. Raises CircuitBreakerTripped when a step
        exhausts its retry budget. If a stop is requested mid-batch,
        the batch's already-started steps complete and the method
        returns without raising — the caller unwinds to a partial
        result from the results already recorded.
        """
        remaining = {
            step.step_id: step
            for step in plan.steps
            if not context.is_complete(step.step_id)
        }

        while remaining:
            ready = ready_steps(
                remaining,
                context,
            )

            if not ready:
                raise PlanningError(
                    "No runnable steps remain, but the plan is not "
                    "complete — this indicates an unresolved dependency."
                )

            output.verbosity(
                1,
                f"Running {len(ready)} step(s): "
                + ", ".join(step.step_id for step in ready),
            )

            results = run_parallel(
                ready,
                self._step_runner(context, user_request),
                max_workers=self.config.parallel_workers,
                stop=stop,
            )

            record_round_results(
                ready,
                results,
                remaining,
                context,
            )

            if stop is not None and stop.requested:
                return

            failed = next(
                (
                    (step, result)
                    for step, result in zip(ready, results)
                    if not result.success
                ),
                None,
            )

            if failed is not None:
                step, result = failed

                raise CircuitBreakerTripped(
                    step,
                    list(result.attempts),
                )

    def _step_runner(
        self,
        context: RunContext,
        user_request: str,
    ) -> Callable:
        return lambda step: self.step_executor.execute(
            step,
            context,
            user_request=user_request,
        )

    def run_direct_call(
        self,
        *,
        prompt: str,
        direct_call: ToolCall,
        run_id: str,
        stop: StopRequest | None = None,
    ) -> OrchestrationResult:
        """Execute a directly-resolved single tool call and synthesize its
        answer without passing through the planner / tool-matcher stages."""

        if stop is not None and stop.requested:
            return self.stopped_result(
                plan=None,
                context=RunContext(),
                replans_used=0,
                run_id=run_id,
            )

        tool_def = self.tools.get(direct_call.name)
        denial = self.tool_policy.denial_reason(
            direct_call.name, tool_def
        )
        if denial is None and self.tool_policy.requires_approval(tool_def):
            denial = (
                f"Tool '{direct_call.name}' is mutating and requires "
                "explicit approval; approval was not granted."
            )
        if denial is not None:
            result = MCPToolResult.error(denial)
        else:
            result = self.executor.execute(direct_call)

        step = PlanStep(
            step_id="direct",
            description=f"Direct tool call: {direct_call.name}",
            depends_on=(),
        )
        step_result = StepResult(
            step=step,
            success=not result.is_error,
            attempts=(),
            result=result,
        )

        context = RunContext()
        context.record(step_result)
        plan = Plan.from_raw(
            [{"id": "direct", "description": step.description, "depends_on": []}],
            max_steps=self.config.max_plan_steps,
        )

        if result.is_error:
            output.verbosity(1, f"Direct tool {direct_call.name} failed.")
            return OrchestrationResult(
                success=False,
                answer=f"Direct tool {direct_call.name} failed: {result.error_message or ''}",
                plan=plan,
                step_results=(step_result,),
                replans_used=0,
                run_id=run_id,
            )

        answer = self.synthesizer.synthesize(
            prompt,
            plan,
            context,
            generation=0,
        )

        output.verbosity(1, "Synthesis completed (direct)")
        return OrchestrationResult(
            success=True,
            answer=answer,
            plan=plan,
            step_results=(step_result,),
            replans_used=0,
            run_id=run_id,
        )

    # ========================================================
    # Result helpers
    # ========================================================

    def stopped_result(
        self,
        *,
        plan: Plan | None,
        context: RunContext,
        replans_used: int,
        run_id: str,
    ) -> OrchestrationResult:
        """Build the partial result a stopped run returns instead of
        raising, so whatever steps completed aren't discarded."""

        return OrchestrationResult(
            success=False,
            answer=partial_answer_text(context),
            plan=plan,
            step_results=context.all_results(),
            replans_used=replans_used,
            run_id=run_id,
            stopped=True,
        )

    def replan_budget_exhausted(
        self,
        *,
        plan: Plan,
        context: RunContext,
        exception: CircuitBreakerTripped,
        replans_used: int,
        run_id: str,
        logger,
    ) -> OrchestrationResult:
        output.verbosity(
            1,
            "Replan budget exhausted; aborting.",
        )

        logger.error(
            "Replan budget exhausted; aborting the run.",
            extra={
                "event": "escalation_exhausted",
                "step_id": exception.step.step_id,
            },
        )

        log_run_completed(
            logger,
            success=False,
            replans_used=replans_used,
            step_count=len(plan.steps),
        )

        return OrchestrationResult(
            success=False,
            answer=(
                "The request could not be completed: "
                f"step '{exception.step.step_id}' "
                f"({exception.step.description!r}) kept failing "
                f"after {len(exception.attempts)} attempt(s)."
            ),
            plan=plan,
            step_results=context.all_results(),
            replans_used=replans_used,
            run_id=run_id,
        )

    def replanning_failed(
        self,
        *,
        plan: Plan,
        context: RunContext,
        exception: PlanningError,
        replans_used: int,
        run_id: str,
        logger,
    ) -> OrchestrationResult:
        output.verbosity(
            1,
            f"Replanning failed: {exception}",
        )

        log_run_completed(
            logger,
            success=False,
            replans_used=replans_used,
            step_count=0,
        )

        return OrchestrationResult(
            success=False,
            answer=(
                "The request could not be completed and "
                f"replanning failed: {exception}"
            ),
            plan=plan,
            step_results=context.all_results(),
            replans_used=replans_used,
            run_id=run_id,
        )
