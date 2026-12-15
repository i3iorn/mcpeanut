from __future__ import annotations

from collections.abc import Sequence

from peanut_tools import ToolExecutor, ToolRegistry
from ..config import (
    DEFAULT_PROVIDER,
    MAX_TOOL_RESULT_CHARS,
    REQUIRE_TOOL_APPROVAL_FOR_MUTATIONS,
    TOOL_ALLOWLIST,
    TOOL_DENYLIST,
    OrchestrationConfig,
)
from mcpeanut.tool_policy import ToolPolicy
from peanut_logging import get_logger, run_context
from peanut_mcp import MCPServerManager
from mcpeanut.console.output import output
from peanut_core.stop import StopRequest

from .context import RunContext
from .example_writer import ToolMatcherTrainingWriter
from .models import OrchestrationResult, PlanningError
from .planner import Planner
from .plan_executor import PlanExecutor, display_plan, log_run_completed
from .stages import StageProviders
from .step_executor import StepExecutor
from .synthesizer import Synthesizer, budget_for_context
from .gatekeeper import Gatekeeper
from .tool_matcher import ToolMatcher
from .verifier import Verifier
from .direct_resolver import resolve_direct  # NEW: single-tool shortcut
from mcpeanut.improvement.lessons import LessonStore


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
        tool_policy: ToolPolicy | None = None,
        base_url: str | None = None,
    ) -> None:
        self.tools = tools
        self.config = config
        self.provider = provider
        self.base_url = base_url
        self.tool_policy = tool_policy or ToolPolicy(
            allow=TOOL_ALLOWLIST,
            deny=TOOL_DENYLIST,
            require_approval_for_mutations=REQUIRE_TOOL_APPROVAL_FOR_MUTATIONS,
        )

        self.training_example_writer = self._create_training_writer(
            training_examples_path
        )

        # Stage providers are built per stage by StageProviders
        # (see stages.py): it resolves each stage's model/limits
        # and shares one client between stages that resolve to
        # identical settings, which for llama.cpp avoids loading
        # the same GGUF once per stage at startup.
        self._stage_providers = StageProviders(
            provider=provider,
            default_model=default_model,
            config=config,
            context_length=context_length,
            max_output_tokens=max_output_tokens,
            base_url=base_url,
        )

        self.planner = Planner(
            self._stage_providers.client("planner"),
            config,
        )

        self.tool_matcher = ToolMatcher(
            self._stage_providers.client("tool_matcher")
        )

        synth_context, synth_max_output = self._stage_providers.limits(
            "synthesizer"
        )
        synth_context_chars, synth_step_chars = budget_for_context(
            synth_context, synth_max_output
        )
        self.synthesizer = Synthesizer(
            self._stage_providers.client("synthesizer"),
            max_context_chars=synth_context_chars,
            per_step_chars=synth_step_chars,
        )

        self.verifier: Verifier | None = None
        if any(
            role.name == "verifier" and role.enabled
            for role in config.active_roles()
        ):
            self.verifier = Verifier(
                self._stage_providers.client("verifier")
            )

        self.executor = ToolExecutor(
            mcp=mcp,
            registry=tools,
            max_result_chars=MAX_TOOL_RESULT_CHARS,
        )

        self.lessons: LessonStore | None = None
        if config.lessons_file:
            self.lessons = LessonStore(config.lessons_file)

        self.step_executor = StepExecutor(
            tool_matcher=self.tool_matcher,
            tools=tools,
            executor=self.executor,
            config=config,
            training_example_writer=self.training_example_writer,
            lessons=self.lessons,
            tool_policy=self.tool_policy,
        )

        self.gatekeeper = Gatekeeper(config=config)

        self.plan_executor = PlanExecutor(
            planner=self.planner,
            step_executor=self.step_executor,
            executor=self.executor,
            synthesizer=self.synthesizer,
            tools=tools,
            config=config,
            tool_policy=self.tool_policy,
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

    @property
    def verifier_client(self):
        return self.verifier.provider if self.verifier is not None else None

    @verifier_client.setter
    def verifier_client(self, provider) -> None:
        if self.verifier is None:
            raise RuntimeError("verifier role is not enabled")
        self.verifier.provider = provider

    def switch_stage_models(
        self,
        provider_name: str,
        model: str,
        *,
        preserve_configured_models: bool = False,
    ) -> None:
        """Rebuild every stage client on ``provider_name``/``model``.

        Backs interactive ``/model`` and ``/provider`` switches: the
        plain agent swaps via ``Agent.with_new_model`` /
        ``with_new_provider``, and this keeps the orchestrator's
        planner, tool matcher, and synthesizer on the same provider
        and model instead of silently continuing with the startup
        ones. (Switching used to be refused outright in orchestrated
        mode because the stage clients could not be repointed; they
        are ordinary provider clients now.)

        Each stage keeps its own context/output limits; stages with
        identical settings still share one client through the
        factory's rebuilt dedupe cache.
        """

        self.provider = provider_name

        clients = self._stage_providers.switch(
            provider_name,
            model,
            preserve_configured_models=preserve_configured_models,
        )
        self.planner.provider = clients["planner"]
        self.tool_matcher.provider = clients["tool_matcher"]
        self.synthesizer.provider = clients["synthesizer"]
        if self.verifier is not None:
            self.verifier.provider = clients["verifier"]

    # ========================================================
    # Public API
    # ========================================================

    def run(
        self,
        prompt: str,
        *,
        session_context: str | Sequence[tuple[str, str]] | None = None,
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

                try:
                    result = self._run_with_context(
                        prompt=prompt,
                        session_context=session_context,
                        run_id=run_id,
                        logger=logger,
                        stop=stop,
                    )
                except BaseException as exc:
                    if self.training_example_writer is not None:
                        try:
                            self.training_example_writer.record_run_outcome(
                                run_id=run_id,
                                success=False,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                        except Exception:  # pragma: no cover - best effort
                            _logger.warning(
                                "Failed to record run outcome.",
                                exc_info=True,
                            )
                    raise

                if self.training_example_writer is not None:
                    try:
                        step_results = result.step_results
                        self.training_example_writer.record_run_outcome(
                            run_id=run_id,
                            success=result.success,
                            stopped=result.stopped,
                            answer=result.answer,
                            step_count=(
                                len(result.plan.steps)
                                if result.plan is not None
                                else 0
                            ),
                            step_successes=sum(
                                1 for item in step_results if item.success
                            ),
                            step_failures=sum(
                                1 for item in step_results if not item.success
                            ),
                        )
                    except Exception:  # pragma: no cover - best effort
                        _logger.warning(
                            "Failed to record run outcome.", exc_info=True
                        )

                return result

    def _run_with_context(
        self,
        *,
        prompt: str,
        session_context: str | Sequence[tuple[str, str]] | None,
        run_id: str,
        logger,
        stop: StopRequest | None = None,
    ) -> OrchestrationResult:
        replans_used = 0
        generation = 0

        context = RunContext()

        output.verbosity(1, "Planning...")

        if stop is not None and stop.requested:
            return self.plan_executor.stopped_result(
                plan=None,
                context=context,
                replans_used=replans_used,
                run_id=run_id,
            )

        # =========================================================
        # Direct single-tool resolution (P1 - single-tool shortcut)
        # =========================================================
        direct_call = resolve_direct(
            prompt, self.tool_policy.filter_tools(self.tools.definitions)
        )
        if direct_call is not None:
            _logger.info(f"Direct tool resolution: {direct_call.name}")
            return self.plan_executor.run_direct_call(
                prompt=prompt,
                direct_call=direct_call,
                run_id=run_id,
                stop=stop,
            )

        try:
            plan = self.planner.plan(
                prompt,
                self.tools,
                session_context=session_context,
            )
        except PlanningError as exc:
            output.verbosity(1, f"Planning failed: {exc}")

            log_run_completed(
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

        display_plan(plan)

        # Gatekeeper pre-execution evaluation. A blocked plan spends one
        # replan from the same shared budget as execution replans; the
        # revised plan is re-evaluated before it is allowed to run.
        while True:
            proceed, plan_conf, plan_reason = self.gatekeeper.evaluate_plan(
                plan, prompt
            )
            if proceed:
                break

            _logger.info(
                "Gatekeeper blocked execution.",
                extra={"event": "gatekeeper_blocked", "reason": plan_reason},
            )

            if replans_used >= self.config.max_replans:
                log_run_completed(
                    logger,
                    success=False,
                    replans_used=replans_used,
                    step_count=len(plan.steps),
                )
                return OrchestrationResult(
                    success=False,
                    answer=f"Gatekeeper blocked: {plan_reason}",
                    plan=plan,
                    replans_used=replans_used,
                    run_id=run_id,
                )

            if not self.gatekeeper.trigger_replan_loop(
                reason=plan_reason, user_request=prompt
            ):
                log_run_completed(
                    logger,
                    success=False,
                    replans_used=replans_used,
                    step_count=len(plan.steps),
                )
                return OrchestrationResult(
                    success=False,
                    answer=f"Gatekeeper blocked: {plan_reason}",
                    plan=plan,
                    replans_used=replans_used,
                    run_id=run_id,
                )

            replans_used += 1
            generation += 1
            try:
                plan = self.planner.replan(
                    prompt=prompt,
                    tools=self.tools,
                    failure_context=plan_reason,
                    session_context=session_context,
                )
            except PlanningError as exc:
                log_run_completed(
                    logger,
                    success=False,
                    replans_used=replans_used,
                    step_count=len(plan.steps),
                )
                return OrchestrationResult(
                    success=False,
                    answer=f"Gatekeeper blocked and re-plan failed: {exc}",
                    plan=plan,
                    replans_used=replans_used,
                    run_id=run_id,
                )
            display_plan(plan)

        plan, context, replans_used, generation, failure = (
            self.plan_executor.execute_plan_loop(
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

        # Synthesis + post-execution gate. Each failed answer gate check
        # consumes one shared replan; the revised answer is re-evaluated
        # before it can be returned, bounded by max_replans.
        while True:
            output.verbosity(1, "Synthesizing final answer...")

            if stop is not None and stop.requested:
                log_run_completed(
                    logger,
                    success=False,
                    replans_used=replans_used,
                    step_count=len(context.all_results()),
                )
                return self.plan_executor.stopped_result(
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
            if proceed and self.verifier is not None:
                verdict = self.verifier.verify(
                    prompt,
                    plan,
                    context,
                    answer=answer,
                    generation=generation,
                )
                if not verdict.passed:
                    proceed = False
                    ans_reason = f"Verifier rejected answer: {verdict.reason}"
                    _logger.info(
                        "Verifier rejected final answer.",
                        extra={
                            "event": "verifier_rejected",
                            "reason": verdict.reason,
                        },
                    )
            if proceed:
                output.verbosity(1, "Run completed successfully.")
                log_run_completed(
                    logger,
                    success=True,
                    replans_used=replans_used,
                    step_count=len(plan.steps),
                )
                return result_for_gate

            _logger.info(
                "Gatekeeper blocked final answer.",
                extra={"event": "gatekeeper_blocked_post", "reason": ans_reason},
            )

            if replans_used >= self.config.max_replans or not (
                self.gatekeeper.trigger_replan_loop(
                    reason=ans_reason, user_request=prompt
                )
            ):
                failed_result = OrchestrationResult(
                    success=False,
                    answer=f"Gatekeeper blocked final answer: {ans_reason}",
                    plan=plan,
                    step_results=context.all_results(),
                    replans_used=replans_used,
                    run_id=run_id,
                )
                log_run_completed(
                    logger,
                    success=False,
                    replans_used=replans_used,
                    step_count=len(plan.steps),
                )
                return failed_result

            replans_used += 1
            generation += 1
            try:
                revised_plan = self.planner.replan(
                    prompt=prompt,
                    tools=self.tools,
                    failure_context=ans_reason,
                    session_context=session_context,
                )
            except PlanningError as exc:
                failed_result = OrchestrationResult(
                    success=False,
                    answer=(
                        f"Gatekeeper blocked final answer: {ans_reason} "
                        f"(re-plan failed: {exc})"
                    ),
                    plan=plan,
                    step_results=context.all_results(),
                    replans_used=replans_used,
                    run_id=run_id,
                )
                log_run_completed(
                    logger,
                    success=False,
                    replans_used=replans_used,
                    step_count=len(plan.steps),
                )
                return failed_result

            plan = revised_plan
            plan, context, replans_used, generation, failure = (
                self.plan_executor.execute_plan_loop(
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
