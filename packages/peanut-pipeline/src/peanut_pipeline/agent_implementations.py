from __future__ import annotations

from .agent_base import PipelineAgent
from .state import PipelineState


class PlanningAgent(PipelineAgent):
    name = "planner"

    def __init__(self, config: dict | None = None):
        self.config = config or {}

    def run(self, state: PipelineState) -> PipelineState:
        # Placeholder: real planning would use planner stage
        state.output = f"[planning] prompt: {state.prompt[:100]}"
        return state


class MatchingAgent(PipelineAgent):
    name = "tool_matcher"

    def __init__(self, config: dict | None = None):
        self.config = config or {}

    def run(self, state: PipelineState) -> PipelineState:
        state.output = f"[matching] context: {state.context[:100]}"
        return state


class SynthesizingAgent(PipelineAgent):
    name = "synthesizer"

    def __init__(self, config: dict | None = None):
        self.config = config or {}

    def run(self, state: PipelineState) -> PipelineState:
        state.output = f"[synthesis] output: {state.output or state.prompt}"
        return state
