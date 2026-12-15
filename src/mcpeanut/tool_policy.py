"""Shared config-driven tool access policy for both loop types."""

from __future__ import annotations

from collections.abc import Iterable

from peanut_core.tools import ToolDefinition


class ToolPolicy:
    """Allow/deny plus fail-closed mutation approval policy.

    Empty ``allow`` means every registered tool is allowed; ``deny``
    always wins. When ``require_approval_for_mutations`` is true, a
    tool without MCP ``readOnlyHint`` (i.e. a likely mutation) needs an
    explicit approval callback; if none is supplied the call is denied
    (safe for background/non-interactive runs).

    Shared by the plain runner loop and the orchestration pipeline so
    both enforce the same configured access rules.
    """

    __slots__ = ("allow", "deny", "require_approval_for_mutations")

    def __init__(
        self,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        require_approval_for_mutations: bool = False,
    ) -> None:
        self.allow = tuple(allow)
        self.deny = tuple(deny)
        self.require_approval_for_mutations = bool(
            require_approval_for_mutations
        )

    def denial_reason(
        self,
        tool_name: str,
        tool_def: ToolDefinition | None = None,
    ) -> str | None:
        if tool_name in self.deny:
            return f"Tool '{tool_name}' is denied by tools.deny."
        if self.allow and tool_name not in self.allow:
            return f"Tool '{tool_name}' is not in tools.allow."
        return None

    def allows(self, tool_name: str) -> bool:
        return self.denial_reason(tool_name) is None

    def is_mutation(self, tool_def: ToolDefinition | None) -> bool:
        return tool_def is not None and not tool_def.read_only

    def requires_approval(self, tool_def: ToolDefinition | None) -> bool:
        return self.require_approval_for_mutations and self.is_mutation(
            tool_def
        )

    def filter_tools(
        self, tools: Iterable[ToolDefinition]
    ) -> tuple[ToolDefinition, ...]:
        """Return tools permitted by allow/deny lists, preserving order."""

        return tuple(
            tool for tool in tools if self.allows(tool.name)
        )

    def __repr__(self) -> str:
        return (
            "ToolPolicy("
            f"allow={self.allow!r}, deny={self.deny!r}, "
            "require_approval_for_mutations="
            f"{self.require_approval_for_mutations!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ToolPolicy):
            return NotImplemented
        return (
            self.allow == other.allow
            and self.deny == other.deny
            and self.require_approval_for_mutations
            == other.require_approval_for_mutations
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.allow,
                self.deny,
                self.require_approval_for_mutations,
            )
        )
