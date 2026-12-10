import time
from dataclasses import dataclass, field
from typing import Any, Dict

@dataclass
class HookContext:
    hook_name: str
    location: str
    state: Dict[str, Any] = field(default_factory=dict)
    payload: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=lambda: time.time())

@dataclass
class HookSpec:
    name: str
    location: str
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class HookRequest:
    hook_name: str
    payload: Dict[str, Any] = field(default_factory=dict)
    state: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    categories: list[str] | None = None
