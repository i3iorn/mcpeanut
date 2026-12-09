from __future__ import annotations

from collections.abc import Callable

from mcpeanut.providers import ModelSettings, create_provider
from mcpeanut.tools import ToolExecutor, ToolRegistry, ToolCall
from ..config import DEFAULT_PROVIDER, OrchestrationConfig
from ..logging import get_logger, run_context
from mcpeanut.mcp_client import MCPServerManager
from mcpeanut.output import output
from mcpeanut.stop import StopRequest

from .context import RunContext
from .example_writer import ToolMatcherTrainingWriter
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
from .gatekeeper import Gatekeeper
from .tool_matcher import ToolMatcher
from .direct_resolver import resolve_direct  # NEW: single-tool shortcut


_logger = get_logger("orchestrator")


class Orchestrator:
    """
    Runs the multi-model orchestration pipeline:

        plan
          ↓
        execute steps
          ↓
        retry / escalate / replan
          ↓
        synthesize

    Independent steps are executed concurrently whenever their
    dependencies have completed.
    """

    def __init__(
        self,
        *,
        default_model: str,
        mcp: MCPServerManager,
        tools: ToolRegistry,
        config: OrchestrationConfig,
        provider: str = DEFAULT_PROVIDER,
        context_length: int | None = None,
        max_output_tokens: int | None = None,
        training_examples_path: str | None = None,
    ) -> None:
        self.tools = tools
        self.config = config
        self.provider = provider

        self.training_example_writer = self._create_training_writer(
            training_examples_path
        )

        self.planner = Planner(
            self._create_stage_provider(
                provider=provider,
                model=config.resolved_planner_model(default_model),
                context_length=context_length,
                default_context_length=config.planner_context_length,
                max_output_tokens=max_output_tokens,
                default_max_output_tokens=config.planner_max_output_tokens,
            ),
            config,
        )

        self.tool_matcher = ToolMatcher(
            self._create_stage_provider(
                provider=provider,
                model=config.resolved_tool_matcher_model(default_model),
                context_length=context_length,
                default_context_length=config.tool_matcher_context_length,
                max_output_tokens=max_output_tokens,
                default_max_output_tokens=config.tool_matcher_max_output_tokens,
            )
        )

        self.synthesizer = Synthesizer(
            self._create_stage_provider(
                provider=provider,
                model=config.resolved_synthesizer_model(default_model),
                context_length=context_length,
                default_context_length=config.synthesizer_context_length,
                max_output_tokens=max_output_tokens,
                default_max_output_tokens=config.synthesizer_max_output_tokens,
            )
        )

        self.executor = ToolExecutor(
            mcp=mcp,
            registry=tools,
        )

        self.step_executor = StepExecutor(
            tool_matcher=self.tool_matcher,
            tools=tools,
            executor=self.executor,
            config=config,
            training_example_writer=self.training_example_writer,
        )

        self.gatekeeper = Gatekeeper(
            config=config,
            confidence_threshold=0.75,
        )

    # ========================================================
    # Construction helpers
    # ========================================================

    @staticmethod
    def _create_training_writer(
        path: str | None,
    ) -> ToolMatcherTrainingWriter | None:
        if not path:
            return None

        return ToolMatcherTrainingWriter(path)

    @staticmethod
    def _create_stage_provider(
        *,
        provider: str,
        model: str,
        context_length: int | None,
        default_context_length: int,
        max_output_tokens: int | None,
        default_max_output_tokens: int,
    ):
        """
        Build a provider for one orchestration stage.

        Explicit CLI overrides take precedence over stage-specific
        configuration.
        """
        settings = ModelSettings(
            model=model,
            context_length=(
                context_length
                if context_length is not None
                else default_context_length
            ),
            max_output_tokens=(
                max_output_tokens
                if max_output_tokens is not None
                else default_max_output_tokens
            ),
        )

        return create_provider(provider, settings)

    # ========================================================
    # Stage provider accessors
    # ========================================================

    @property
    def planner_client(self):
        return self.planner.provider

    @planner_client.setter
    def planner_client(self, provider) -> None:
        self.planner.provider = provider

    @property
    def tool_matcher_client(self):
        return self.tool_matcher.provider

    @tool_matcher_client.setter
    def tool_matcher_client(self, provider) -> None:
        self.tool_matcher.provider = provider

    @property
    def synthesizer_client(self):
        return self.synthesizer.provider

    @synthesizer_client.setter
    def synthesizer_client(self, provider) -> None:
        self.synthesizer.provider = provider

    # ========================================================
    # Public API
    # ========================================================

    def run(
        self,
        prompt: str,
        *,
        session_context: str | None = None,
        stop: StopRequest | None = None,
    ) -> OrchestrationResult:
        """
        Execute a complete orchestration run.

        A run may contain multiple plan generations if execution
        failures trigger replanning. `stop`, when given, is checked
        before planning, at every replan-loop iteration, and before
        synthesis; a requested stop there does not raise — it unwinds
        to an OrchestrationResult with `stopped=True` carrying
        whatever step results had already completed, so a partial
        answer isn't discarded.
        """
        logger = get_logger("orchestration")

        # Failure memory is request-scoped, not process-scoped.
        self.executor.reset_failure_memory()

        with run_context() as run_id:
            logger.info(
                "Orchestration run started.",
                extra={
                    "event": "run_started",
                    "prompt": prompt,
                },
            )

            # Same progress affordance as the plain runner loop: one
            # spinner reflects the whole pipeline, planning through
            # synthesis, exactly the way Agent.run presents itself.
            with output.spinner("MCPeanut is working") as spinner:
                if stop is not None:
                    stop.add_on_stop(
                        lambda: spinner.update("Stopping current request")
                    )

                    # Abort whichever stage is mid-call; closing the
                    # others' idle sessions is harmless. Only clients
                    # that can abort (the ollama adapter) opt in.
                    for client in (
                        self.planner_client,
                        self.tool_matcher_client,
                        self.synthesizer_client,
                    ):
                        abort = getattr(client, "abort_request", None)
                        if abort is not None:
                            stop.add_on_stop(abort)

                return self._run_with_context(
                    prompt=prompt,
                    session_context=session_context,
                    run_id=run_id,
                    logger=logger,
                    stop=stop,
                )

    def _run_with_context(
        self,
        *,
        prompt: str,
        session_context: str | None,
        run_id: str,
        logger,
        stop: StopRequest | None = None,
    ) -> OrchestrationResult:
        replans_used = 0
        generation = 0

        context = RunContext()

        output.verbosity(1, "Planning...")

        if stop is not None and stop.requested:
            return self._stopped_result(
                plan=None,
                context=context,
                replans_used=replans_used,
                run_id=run_id,
            )

        # =========================================================
        # Direct single-tool resolution (P1 - single-tool shortcut)
        # =========================================================
        # If the prompt names exactly one available tool and the
        # tool's required arguments can be derived from the prompt,
        # skip the LLM planner entirely and execute that one call.
        direct_call = resolve_direct(prompt, self.tools.definitions)
        if direct_call is not None:
            _logger.info(f"Direct tool resolution: {direct_call.name}")
            return self._run_direct_call(
                prompt=prompt,
                direct_call=direct_call,
                run_id=run_id,
            )

        try:
            plan = self.planner.plan(
                prompt,
                self.tools,
                session_context=session_context,
            )
        except PlanningError as exc:
            output.verbosity(1, f"Planning failed: {exc}")

            self._log_run_completed(
                logger,
                success=False,
                replans_used=replans_used,
                step_count=0,
            )

            return OrchestrationResult(
                success=False,
                answer=f"Unable to plan a response: {exc}",
                plan=None,
                run_id=run_id,
            )

        self._display_plan(plan)

        # Gatekeeper pre-execution evaluation
        proceed, plan_conf, plan_reason = self.gatekeeper.evaluate_plan(
            plan, prompt
        )
        if not proceed:
            _logger.info(
                "Gatekeeper blocked execution.",
                extra={"event": "gatekeeper_blocked", "reason": plan_reason},
            )
            if self.gatekeeper.trigger_replan_loop(
                reason=plan_reason, user_request=prompt
            ):
                replans_used += 1
                # Re-plan with user feedback folded into prompt
                try:
                    revised = self.planner.replan(
                        prompt=f"{prompt}\n\nFeedback from gatekeeper: {plan_reason}",
                        tools=self.tools,
                        failure_context=plan_reason,
                        session_context=None,
                    )
                    plan = revised
                    self._display_plan(plan)
                except PlanningError:
                    return OrchestrationResult(
                        success=False,
                        answer=f"Gatekeeper blocked and re-plan failed: {plan_reason}",
                        plan=plan,
                        run_id=run_id,
                    )
            else:
                return OrchestrationResult(
                    success=False,
                    answer=f"Gatekeeper blocked: {plan_reason}",
                    plan=plan,
                    run_id=run_id,
                )

        plan, context, replans_used, generation, failure = (
            self._execute_plan_loop(
                prompt=prompt,
                plan=plan,
                context=context,
                replans_used=replans_used,
                generation=generation,
                session_context=session_context,
                run_id=run_id,
                logger=logger,
                stop=stop,
            )
        )
        if failure is not None:
            return failure

        output.verbosity(1, "Synthesizing final answer...")

        if stop is not None and stop.requested:
            self._log_run_completed(
                logger,
                success=False,
                replans_used=replans_used,
                step_count=len(context.all_results()),
            )

            return self._stopped_result(
                plan=plan,
                context=context,
                replans_used=replans_used,
                run_id=run_id,
            )

        answer = self.synthesizer.synthesize(
            prompt,
            plan,
            context,
            generation=generation,
        )

        # Gatekeeper post-execution evaluation
        result_for_gate = OrchestrationResult(
            success=True,
            answer=answer,
            plan=plan,
            step_results=context.all_results(),
            replans_used=replans_used,
            run_id=run_id,
        )
        proceed, ans_conf, ans_reason = self.gatekeeper.evaluate_answer(
            result_for_gate, prompt
        )
        if not proceed:
            _logger.info(
                "Gatekeeper blocked final answer.",
                extra={"event": "gatekeeper_blocked_post", "reason": ans_reason},
            )
            if (
                replans_used < self.config.max_replans
                and self.gatekeeper.trigger_replan_loop(
                    reason=ans_reason, user_request=prompt
                )
            ):
                replans_used += 1
                try:
                    revised_plan = self.planner.replan(
                        prompt=f"{prompt}\n\nFeedback from gatekeeper: {ans_reason}",
                        tools=self.tools,
                        failure_context=ans_reason,
                        session_context=None,
                    )
                    generation += 1
                    revised_plan, context, replans_used, generation, failure = (
                        self._execute_plan_loop(
                            prompt=prompt,
                            plan=revised_plan,
                            context=context,
                            replans_used=replans_used,
                            generation=generation,
                            session_context=session_context,
                            run_id=run_id,
                            logger=logger,
                            stop=stop,
                        )
                    )
                    if failure is not None:
                        return failure
                    answer = self.synthesizer.synthesize(
                        prompt,
                        revised_plan,
                        context,
                        generation=generation,
                    )
                    result_for_gate = OrchestrationResult(
                        success=True,
                        answer=answer,
                        plan=revised_plan,
                        step_results=context.all_results(),
                        replans_used=replans_used,
                        run_id=run_id,
                    )
                    plan = revised_plan
                except PlanningError:
                    result_for_gate.success = False
                    result_for_gate.answer = f"Gatekeeper blocked final answer: {ans_reason}"
            else:
                result_for_gate.success = False
                result_for_gate.answer = f"Gatekeeper blocked final answer: {ans_reason}"

        output.verbosity(1, "Run completed successfully.")

        if result_for_gate.success == False:
            self._log_run_completed(
                logger,
                success=False,
                replans_used=replans_used,
                step_count=len(plan.steps),
            )
            return result_for_gate

        self._log_run_completed(
            logger,
            success=True,
            replans_used=replans_used,
            step_count=len(plan.steps),
        )

        return OrchestrationResult(
            success=True,
            answer=answer,
            plan=plan,
            step_results=context.all_results(),
            replans_used=replans_used,
            run_id=run_id,
        )

    # ========================================================
    # Replanning
    # ========================================================

    def _replan(
        self,
        *,
        prompt: str,
        plan: Plan,
        context: RunContext,
        exception: CircuitBreakerTripped,
        replans_used: int,
        session_context: str | None,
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

    def _execute_plan_loop(
        self,
        *,
        prompt: str,
        plan: Plan,
        context: RunContext,
        replans_used: int,
        generation: int,
        session_context: str | None,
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
                    self._stopped_result(
                        plan=plan,
                        context=context,
                        replans_used=replans_used,
                        run_id=run_id,
                    ),
                )

            plan_context = RunContext()

            try:
                self._run_plan_to_completion(
                    plan,
                    plan_context,
                    user_request=prompt,
                    stop=stop,
                )
            except CircuitBreakerTripped as exc:
                self._merge_results(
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
                        self._stopped_result(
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
                        self._replan_budget_exhausted(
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
                    plan = self._replan(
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
                        self._replanning_failed(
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

            self._merge_results(
                target=context,
                source=plan_context,
                generation=generation,
            )
            return plan, context, replans_used, generation, None

    def _run_plan_to_completion(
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
            ready = self._get_ready_steps(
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
                self._execute_step(context, user_request),
                max_workers=self.config.parallel_workers,
                stop=stop,
            )

            self._record_round_results(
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

    @staticmethod
    def _get_ready_steps(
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

    def _execute_step(
        self,
        context: RunContext,
        user_request: str,
    ) -> Callable:
        return lambda step: self.step_executor.execute(
            step,
            context,
            user_request=user_request,
        )

    @staticmethod
    def _record_round_results(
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

    def _run_direct_call(
        self,
        *,
        prompt: str,
        direct_call: ToolCall,
        run_id: str,
    ) -> OrchestrationResult:
        """Execute a directly-resolved single tool call and synthesize its
        answer without passing through the planner / tool-matcher stages."""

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
    # Result / run helpers
    # ========================================================

    def _stopped_result(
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
            answer=self._partial_answer_text(context),
            plan=plan,
            step_results=context.all_results(),
            replans_used=replans_used,
            run_id=run_id,
            stopped=True,
        )

    @staticmethod
    def _partial_answer_text(context: RunContext) -> str:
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

    @staticmethod
    def _merge_results(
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

    @staticmethod
    def _display_plan(plan: Plan) -> None:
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

    @staticmethod
    def _log_run_completed(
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

    def _replan_budget_exhausted(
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

        self._log_run_completed(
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

    def _replanning_failed(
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

        self._log_run_completed(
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
