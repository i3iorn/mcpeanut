from __future__ import annotations

import yaml
from pathlib import Path
from .agent_base import PipelineAgent
from .agent_implementations import PlanningAgent, MatchingAgent, SynthesizingAgent

_AGENT_MAP = {
    "planner": PlanningAgent,
    "tool_matcher": MatchingAgent,
    "matcher": MatchingAgent,
    "synthesizer": SynthesizingAgent,
    "synthesis": SynthesizingAgent,
}


def load_agents(config_dir: Path | str = "config/agents") -> list[PipelineAgent]:
    config_dir = Path(config_dir)
    agents: list[PipelineAgent] = []
    for path in sorted(config_dir.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw and isinstance(raw, dict):
            name = raw.get("name", path.stem)
            agent_key = raw.get("agent", name)
            agent_cls = _AGENT_MAP.get(agent_key, PlanningAgent)
            agents.append(agent_cls(config=raw))
    return agents
