from __future__ import annotations

from abc import ABC, abstractmethod
from .state import PipelineState


class PipelineAgent(ABC):
    name: str = ""

    @abstractmethod
    def run(self, state: PipelineState) -> PipelineState:
        raise NotImplementedError
