from __future__ import annotations

import os

from mcpeanut.agent import Agent
from mcpeanut.internal_tools import InternalState
from peanut_mcp import ServerConfig
from mcpeanut.feedback import ask_feedback
from peanut_logging import get_logger
from peanut_mcp import MCPServerManager
from mcpeanut.orchestration import Orchestrator
from peanut_pipeline import Pipeline, load_agents, PipelineState
from peanut_core.stop import StopRequest, StopRequested
from peanut_tools import ToolRegistry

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
        tools: ToolRegistry | None = None,
        internal_state: InternalState | None = None,
    ):
        self.mcp = mcp
        self.max_iterations = max_iterations
        self.context_length = context_length
        self.max_output_tokens = max_output_tokens
        self.orchestrator = orchestrator
        # The one registry object shared by the executor, the
        # command handler, and (when present) the orchestrator.
        # reload_servers() mutates it in place via replace_all(), so
        # it must exist from construction — previously it was only
        # created by the first reload's assignment, which in-place
        # replacement cannot rely on. Falls back to the executor's
        # registry (the same object in normal wiring).
        self.tools = tools if tools is not None else agent.executor.registry
        self.internal_state = internal_state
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

        # Mutate the startup registry object in place rather than
        # only re-pointing this runner at a new one: the interactive
        # CommandHandler (backing /tools, /clear) holds that same
        # object from construction, so swapping registries left it
        # staring at the pre-reload (often empty) tool set while the
        # runner could see the new tools fine.
        self.tools.replace_all(refreshed.definitions)
        refreshed = self.tools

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
        Point the agent at a different provider/model.

        The existing conversation history is preserved across the
        switch — this changes which model answers the next turn,
        not the fact that it's still the same ongoing conversation.

        In orchestrated mode the planner/tool-matcher/synthesizer
        stage clients are rebuilt on the new agent's provider and
        model as well (see Orchestrator.switch_stage_models), so a
        /model or /provider switch is not silently ignored by the
        very pipeline that answers plain prompts interactively.
        Stages are rebuilt first: if that fails, the current agent
        stays in place and the caller reports the failed switch.
        """

        if self.orchestrator is not None:
            self.orchestrator.switch_stage_models(
                agent.get_provider_name(), agent.get_model_name()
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

    def refresh_live_refs(self, handler=None) -> None:
        """Re-point dependent views at this runner's live objects.

        Two dependents snapshot runner-owned state at construction:

        - the built-in ``system_info`` tools, which report
          provider/model from the shared ``InternalState``;
        - an interactive ``CommandHandler``, which snapshots the
          provider client and tool registry.

        Model/provider switches replace the agent (and its
        provider client) and reloads replace the registry, so
        after either, the session calls this to bring both back
        in sync — e.g. /tools showing no tools right after a
        successful /reload loaded them. This used to live in the
        session as getattr-guarded reaching into the runner; the
        runner owns these references, so it owns keeping them
        current. ``handler`` is optional because the
        InternalState sync matters even with no shell attached.
        """

        if self.internal_state is not None:
            self.internal_state.provider = self.agent.get_provider_name()
            model = self.agent.get_model_name()
            if model:
                self.internal_state.model = model

        if handler is None:
            return

        refresh = getattr(handler, "refresh", None)
        if callable(refresh):
            refresh(tools=self.tools, provider=self.agent.provider)
            return

        # Duck-typed handler doubles (tests, future handlers) that
        # expose the snapshotted attributes directly.
        if hasattr(handler, "provider"):
            handler.provider = self.agent.provider
        if hasattr(handler, "tools"):
            handler.tools = self.tools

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
                session_context=self._session_turns(),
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

    def _session_turns(self) -> tuple[tuple[str, str], ...] | None:
        """Prior turns for the planner, as (prompt, answer) pairs.

        Handed over as turns, not a rendered string: the planner
        expands each pair into a real user/assistant message pair,
        so history keeps its roles instead of arriving as a
        transcript blob whose fake ``User:``/``Assistant:`` lines
        a small model can mistake for the current conversation.

        Bounded by the same `context_max_chars` the orchestrator
        already uses to cap step context, dropping the oldest
        turns first (from the copy — recorded history itself is
        kept), so a long-running session can't grow this without
        bound.
        """

        if not self._turn_history:
            return None

        max_chars = self.orchestrator.config.context_max_chars

        def size(turns: list[tuple[str, str]]) -> int:
            return sum(len(p) + len(a) for p, a in turns)

        turns = list(self._turn_history)

        while len(turns) > 1 and size(turns) > max_chars:
            turns.pop(0)

        if turns and size(turns) > max_chars:
            prompt, answer = turns[0]
            answer = answer[: max(0, len(answer) - (size(turns) - max_chars))]
            turns[0] = (prompt, answer)
            prompt = prompt[: max(0, len(prompt) - (size(turns) - max_chars))]
            turns[0] = (prompt, answer)

        return tuple(turns)
