from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PipelineState:
    prompt: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    plan: Any = None
    step_results: list[Any] = field(default_factory=list)
    tool_results: list[Any] = field(default_factory=list)
    output: str = ""
    thoughts: str = ""
    context: str = ""
    generation: int = 0
