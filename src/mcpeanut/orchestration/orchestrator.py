from __future__ import annotations

from ..agent.providers import ModelSettings, create_provider
from ..agent.tools import ToolExecutor, ToolRegistry
from ..logging import get_logger, get_run_id, run_context
from ..config import DEFAULT_PROVIDER, OrchestrationConfig
from .context import RunContext
from .models import (
    CircuitBreakerTripped,
    OrchestrationResult,
    Plan,
    PlanningError,
)
from .planner import Planner
from .replan import build_replan_context
from .step_executor import StepExecutor
from .synthesizer import Synthesizer
from .tool_matcher import ToolMatcher
from .parallel import run_parallel
from .example_writer import ToolMatcherTrainingWriter
from ..mcp_client.server_manager import MCPServerManager
from ..presentation import output

_logger = get_logger("orchestrator")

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

        self.training_example_writer = (
            ToolMatcherTrainingWriter(training_examples_path)
            if training_examples_path
            else None
        )

        # All three stages run on the same provider; only the
        # model and token budgets differ per role. A CLI override
        # (--context-length / --max-output-tokens) replaces the
        # per-role default for every stage when given.
        planner_client = create_provider(
            provider,
            ModelSettings(
                model=config.resolved_planner_model(default_model),
                context_length=(
                    context_length or config.planner_context_length
                ),
                max_output_tokens=(
                    max_output_tokens
                    or config.planner_max_output_tokens
                ),
            ),
        )

        tool_matcher_client = create_provider(
            provider,
            ModelSettings(
                model=config.resolved_tool_matcher_model(default_model),
                context_length=(
                    context_length or config.tool_matcher_context_length
                ),
                max_output_tokens=(
                    max_output_tokens
                    or config.tool_matcher_max_output_tokens
                ),
            ),
        )

        synthesizer_client = create_provider(
            provider,
            ModelSettings(
                model=config.resolved_synthesizer_model(default_model),
                context_length=(
                    context_length or config.synthesizer_context_length
                ),
                max_output_tokens=(
                    max_output_tokens
                    or config.synthesizer_max_output_tokens
                ),
            ),
        )

        self.planner = Planner(planner_client, config)
        self.tool_matcher = ToolMatcher(tool_matcher_client)
        self.synthesizer = Synthesizer(synthesizer_client)

        self.executor = ToolExecutor(mcp=mcp, registry=tools)

        self.step_executor = StepExecutor(
            tool_matcher=self.tool_matcher,
            tools=tools,
            executor=self.executor,
            config=config,
            training_example_writer=self.training_example_writer,
        )

    # --------------------------------------------------------
    # Stage provider accessors
    # --------------------------------------------------------
    #
    # Each stage object owns its provider. These are accessors,
    # not a second copy: holding `self.<role>_client` as its own
    # attribute alongside the stage meant reassigning one left the
    # other pointing at the old provider, which is exactly the
    # kind of silent drift that makes a "swap the model" operation
    # appear to work and then not.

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

                    failure_context = build_replan_context(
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

            answer = self.synthesizer.synthesize(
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
                lambda step: self.step_executor.execute(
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

