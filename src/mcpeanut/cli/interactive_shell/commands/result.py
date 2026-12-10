from __future__ import annotations

from dataclasses import dataclass, field

from peanut_mcp import ServerConfig
from mcpeanut.utils import CanBeLogged


@dataclass
class CommandState:
    """Actions a command asks the session to perform on its behalf.

    Commands like /model and /reload have no reference to the
    AgentRunner or MCP client they run inside, so instead of acting
    directly they hand the session typed instructions through
    CommandResult.state. Typing these fields — rather than the old
    `state: dict` side-channel — makes a "wrong key" mismatch
    impossible: the field either exists or it doesn't.
    """

    model: str | None = None
    provider: str | None = None
    provider_model: str | None = None
    persist: bool = False
    server_configs: list[ServerConfig] | None = None


@dataclass
class CommandResult(CanBeLogged):
    handled: bool
    error: Exception | None = None
    message: list[str] = field(default_factory=list)
    break_loop: bool = False
    pass_to_agent: bool = False
    state: CommandState = field(default_factory=CommandState)
