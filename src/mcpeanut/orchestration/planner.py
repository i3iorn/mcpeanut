from __future__ import annotations

import json

from ..agent.protocols import ProviderClient
from ..agent.tools import ToolRegistry
from ..config import OrchestrationConfig
from .models import Plan, PlanningError
from ..logging import get_logger
from ..presentation import output

_PLANNER_SYSTEM_PROMPT = """
You are a planning assistant. Break the user's request into an
ordered list of concrete steps, each accomplishable by calling
exactly one tool from the available tools list.

Respond with ONLY a JSON object of this exact shape, no prose,
no markdown code fences:

{"steps": [{"id": "1", "description": "...", "depends_on": []}]}

Rules:
- "id" is a short unique string identifying the step.
- "description" states precisely what the step should accomplish.
- "depends_on" lists the ids of steps whose output this step
  needs before it can run. Use [] if the step is independent.
- Keep the plan as short as possible. Never invent steps that
  don't map to one of the available tools.
- If the request can be done in one step, return a single-step plan.
""".strip()

_logger = get_logger("planner")

class Planner:
    """Turns a user prompt into a validated Plan (Part 2.1)."""

    def __init__(
        self,
        provider: ProviderClient,
        config: OrchestrationConfig,
    ) -> None:

        self.provider = provider
        self.config = config

    def plan(
        self,
        prompt: str,
        tools: ToolRegistry,
    ) -> Plan:
        """Produce a validated plan, retrying on invalid output."""

        return self._plan_with_messages(
            self._initial_messages(prompt, tools)
        )

    def replan(
        self,
        prompt: str,
        tools: ToolRegistry,
        *,
        failure_context: str,
    ) -> Plan:
        """
        Re-invoke the planner after a step exhausted its retry
        budget, with the failure folded into the prompt (Part 2.6).
        """

        messages = self._initial_messages(prompt, tools)

        messages.append(
            {
                "role": "user",
                "content": (
                    "The previous plan could not be completed: "
                    f"{failure_context}\n"
                    "Produce a revised plan that avoids this failure."
                ),
            }
        )

        return self._plan_with_messages(messages)

    # --------------------------------------------------------
    # Internals
    # --------------------------------------------------------

    def _initial_messages(
        self,
        prompt: str,
        tools: ToolRegistry,
    ) -> list[dict]:

        tool_summaries = [
            {"name": tool.name, "description": tool.description}
            for tool in tools
        ]

        return [
            {
                "role": "system",
                "content": _PLANNER_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    f"Available tools: {json.dumps(tool_summaries)}\n"
                    f"User request: {prompt}"
                ),
            },
        ]

    def _plan_with_messages(
        self,
        messages: list[dict],
    ) -> Plan:

        last_error: str = "unknown error"
        attempts = self.config.max_planner_retries + 1

        for attempt in range(1, attempts + 1):

            output.verbosity(2, f"Planner attempt {attempt}/{attempts}...")
            output.verbosity(3, 
                f"Planner prompt: {messages[-1]['content']}"
            )

            response = self.provider.chat(
                messages=messages,
                tools=[],
            )

            raw_output = response.content

            output.verbosity(3, 
                f"Planner raw output: {raw_output}"
            )

            _logger.debug(
                "Planner attempt.",
                extra={
                    "event": "planner_attempt",
                    "attempt": attempt,
                    "prompt": messages[-1]["content"],
                    "raw_output": raw_output,
                },
            )

            try:
                parsed = _parse_json_object(raw_output)
                plan = Plan.from_raw(
                    parsed,
                    max_steps=self.config.max_plan_steps,
                )

            except (PlanningError, json.JSONDecodeError) as exc:

                last_error = str(exc)

                output.verbosity(2, 
                    f"Planner attempt {attempt} invalid: "
                    f"{last_error}"
                )

                _logger.warning(
                    "Planner returned an invalid plan.",
                    extra={
                        "event": "plan_invalid",
                        "attempt": attempt,
                        "error": last_error,
                        "raw_output": raw_output,
                    },
                )

                messages.append(
                    {
                        "role": "assistant",
                        "content": raw_output,
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your last output was not a valid plan: "
                            f"{last_error}. Reply again with ONLY the "
                            "corrected JSON object."
                        ),
                    }
                )

                continue

            _logger.info(
                "Plan created.",
                extra={
                    "event": "plan_created",
                    "attempt": attempt,
                    "step_count": len(plan.steps),
                    "steps": [
                        {
                            "id": step.step_id,
                            "description": step.description,
                            "depends_on": list(step.depends_on),
                        }
                        for step in plan.steps
                    ],
                },
            )

            return plan

        _logger.error(
            "Planning failed.",
            extra={
                "event": "planning_failed",
                "attempts": attempts,
                "error": last_error,
            },
        )

        raise PlanningError(
            f"Planner failed to produce a valid plan after "
            f"{attempts} attempt(s): {last_error}"
        )


def _parse_json_object(raw_output: str) -> dict:
    """Parse the planner's raw text as JSON, tolerating code fences."""

    text = raw_output.strip()

    if text.startswith("```"):

        lines = text.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]

        text = "\n".join(lines).strip()

    if not text:
        raise PlanningError("Planner returned an empty response.")

    return json.loads(text)
