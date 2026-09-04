from dataclasses import dataclass, field
from enum import Enum, Flag
from typing import Any, Callable, Dict

class ListenerLifeTime(Enum):
    ONCE = "once"
    PER_SESSION = "per_session"
    PERSISTENT = "persistent"

class ListenerCapabilities(Flag):
    READ_STATE = 0x01
    READ_PAYLOAD = 0x02
    READ_METADATA = 0x04
    ALL = READ_STATE | READ_PAYLOAD | READ_METADATA

@dataclass
class ListenerSpec:
    name: str
    callable: Callable[[Any], Any]
    is_sync: bool = True
    timeout_seconds: float = 0.01
    ttl: int = 2
    budget: int = 1000
    priority: int = 0
    capabilities: ListenerCapabilities = ListenerCapabilities.ALL
    category: str = "default"
    condition: Callable[[Any], bool] | None = None
    cooldown_seconds: float = 0.0
    last_run: float = 0.0
    lifetime: ListenerLifeTime = ListenerLifeTime.PERSISTENT
    max_errors: int = 3
    error_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    memory: Dict[str, Any] = field(default_factory=dict)
    execution_frequency: int = 0
    shadow: bool = False
