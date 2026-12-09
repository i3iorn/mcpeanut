from __future__ import annotations

import os

from mcpeanut.agent import Agent
from mcpeanut.config import ServerConfig
from mcpeanut.feedback import ask_feedback
from mcpeanut.logging import get_logger
from mcpeanut.mcp_client import MCPServerManager
from mcpeanut.orchestration import Orchestrator
from mcpeanut.pipeline import Pipeline, load_agents, PipelineState
from mcpeanut.stop import StopRequest, StopRequested
from mcpeanut.tools import ToolRegistry

_logger = get_logger("interactive_shell.agent_runner")

# The `pipeline` package is still a scaffold: its agents are
# placeholders that emit "[planning] ..." text rather than doing real
# work. Loading it from ./config/agents by default silently shadowed
# the orchestrator in any checkout that happened to have that
# directory, so it is opt-in until the agents are implemented.
_AGENT_PIPELINE_ENV_VAR = "MCPEANUT_AGENT_PIPELINE"


def _agent_pipeline_enabled() -> bool:
    return os.environ.get(_AGENT_PIPELINE_ENV_VAR, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


class AgentRunner:
    def __init__(
        self,
        agent: Agent,
        mcp: MCPServerManager,
        max_iterations: int,
        context_length: int,
        max_output_tokens: int,
        orchestrator: Orchestrator | None,
    ):
        self.mcp = mcp
        self.max_iterations = max_iterations
        self.context_length = context_length
        self.max_output_tokens = max_output_tokens
        self.orchestrator = orchestrator
        self.pipeline = Pipeline()
        if _agent_pipeline_enabled():
            _logger.warning(
                "Experimental agent pipeline enabled via %s; "
                "its agents are placeholders and do not call a model.",
                _AGENT_PIPELINE_ENV_VAR,
                extra={"event": "agent_pipeline_enabled"},
            )
            try:
                for cfg_agent in load_agents():
                    self.pipeline.add(cfg_agent)
            except Exception:
                _logger.exception(
                    "Failed to load the experimental agent pipeline.",
                    extra={"event": "agent_pipeline_load_failed"},
                )
        self.agent = agent

        # The orchestrator has no persistent Conversation the way
        # the plain runner loop does — Orchestrator.run() builds a
        # fresh RunContext per call — so without this, every prompt
        # in an --orchestrate interactive session is planned as if
        # it were the first thing the user ever said.
        self._turn_history: list[tuple[str, str]] = []

    def reload_servers(self, configs: list[ServerConfig]) -> list[tuple[str, str]]:
        """
        Reload the MCP server set and refresh every tool view.

        Swaps the manager's server configuration, starts the freshly
        created clients, and rebuilds the tool registries held by
        the plain runner loop, its executor, and the orchestrator's
        stages from whatever tools the new servers expose. The
        ongoing conversation history is preserved. Returns the list
        of (server_name, error) pairs for servers that failed to
        start.
        """

        self.mcp.load_servers(configs)
        failures = self.mcp.start()

        refreshed = ToolRegistry.from_mcp(
            self.mcp.list_tools()
        )

        self.tools = refreshed
        # removed direct mutation
        self.agent.update_registry(refreshed)

        if self.orchestrator is not None:
            self.orchestrator.tools = refreshed
            self.orchestrator.executor.registry = refreshed
            self.orchestrator.step_executor.tools = refreshed

        _logger.info(
            "Reloaded MCP server configuration.",
            extra={
                "event": "mcp_servers_reloaded",
                "server_names": self.mcp.server_names,
                "failed_servers": [name for name, _ in failures],
            },
        )

        return failures

    def switch_agent(self, agent: Agent) -> None:
        """
        Point the plain-runner loop at a different model.

        Not supported in orchestrated mode: the orchestrator builds
        up to three separate provider clients (planner, tool
        matcher, synthesizer) at construction time, and a bare model
        name has no way to say which of those a caller means to
        replace.

        The existing conversation history is preserved across the
        switch — this changes which model answers the next turn,
        not the fact that it's still the same ongoing conversation.
        """

        if self.orchestrator is not None:
            raise ValueError(
                "Switching models isn't supported in --orchestrate "
                "mode: the planner, tool matcher, and synthesizer "
                "each use their own model."
            )
        prev_agent = self.agent
        # Preserve conversation history across the switch.
        agent.conversation = prev_agent.conversation
        self.agent = agent


        _logger.info(
            "Switched model.",
            extra={
                "event": "model_switched",
                "previous_model": prev_agent.get_model_name(),
                "new_model": self.agent.get_model_name(),
            },
        )

    def run(
        self,
        prompt: str,
        *,
        stop: StopRequest | None = None,
        use_orchestrator: bool = True,
    ) -> str:
        if use_orchestrator and self.pipeline.agents:
            state = PipelineState(prompt=prompt)
            result_state = self.pipeline.run(state)
            answer = result_state.output or ""
            self._turn_history.append((prompt, answer))
            return answer
        if use_orchestrator and self.orchestrator is not None:
            result = self.orchestrator.run(
                prompt,
                session_context=self._render_session_context(),
                stop=stop,
            )

            # The orchestrator unwinds a cancelled run to a partial
            # result rather than an exception; convert it back to the
            # exception the interactive shell already knows how to
            # catch and report, carrying the completed steps along.
            if result.stopped:
                raise StopRequested(
                    partial_answer=result.answer if result.answer else None,
                )

            answer = result.answer
            self._turn_history.append((prompt, answer))
            return answer
        # Plain agent loop: used for casual/conversational prompts and
        # whenever the orchestrator is disabled or bypassed.
        answer = self.agent.run(prompt, stop=stop)
        ask_feedback(
            prompt=prompt,
            answer=answer,
            model=self.agent.get_model_name(),
        )
        return answer

    def _render_session_context(self) -> str | None:
        """Summarize prior turns for the planner.

        Bounded by the same `context_max_chars` the orchestrator
        already uses to cap step context, dropping the oldest turns
        first, so a long-running session can't grow this without
        bound.
        """

        if not self._turn_history:
            return None

        max_chars = self.orchestrator.config.context_max_chars

        def render(turns: list[tuple[str, str]]) -> str:
            lines = ["Earlier in this conversation:"]
            for turn_prompt, turn_answer in turns:
                lines.append(f"User: {turn_prompt}")
                lines.append(f"Assistant: {turn_answer}")
            return "\n".join(lines)

        while len(render(self._turn_history)) > max_chars and len(self._turn_history) > 1:
            self._turn_history.pop(0)

        text = render(self._turn_history)

        if len(text) > max_chars:
            text = text[-max_chars:]

        return text
