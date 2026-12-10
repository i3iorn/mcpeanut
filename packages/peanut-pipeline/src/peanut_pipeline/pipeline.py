from __future__ import annotations

from .state import PipelineState
from .agent_base import PipelineAgent


class Pipeline:
    agents: list[PipelineAgent]

    def __init__(self, agents: list[PipelineAgent] | None = None) -> None:
        self.agents = agents or []

    def add(self, agent: PipelineAgent) -> None:
        self.agents.append(agent)

    def run(self, state: PipelineState | None = None) -> PipelineState:
        current = state or PipelineState()
        for agent in self.agents:
            current = agent.run(current)
        return current

    def loop_until(
        self,
        sub_agents: list[PipelineAgent],
        condition_agent: PipelineAgent,
        state: PipelineState | None = None,
        max_iterations: int = 10,
    ) -> PipelineState:
        current = state or PipelineState()
        for _ in range(max_iterations):
            for agent in sub_agents:
                current = agent.run(current)
            current = condition_agent.run(current)
            # Break when satisfied would be checked via state mutation
            # For simplicity: break after max_iterations or when a flag is set.
            if getattr(current, "loop_satisfied", False):
                break
        return current
