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

    # Wall-clock budget for one sync invocation. This was 0.01 —
    # 10 milliseconds — which essentially any listener doing real
    # work (a file read, a log write, an HTTP call) blew through.
    timeout_seconds: float = 5.0

    # Maximum number of invocations, or None for no limit. This
    # was 2, so a listener registered with defaults ran exactly
    # twice and was then silently refused forever — directly
    # contradicting the PERSISTENT default below. Retiring a
    # listener is `lifetime`'s job; a finite ttl is now opt-in.
    ttl: int | None = None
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
