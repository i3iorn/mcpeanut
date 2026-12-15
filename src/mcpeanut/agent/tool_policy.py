"""Config-driven tool access policy for model-requested tool calls."""

from __future__ import annotations

from dataclasses import dataclass

from peanut_core.tools import ToolDefinition


@dataclass(frozen=True, slots=True)
class ToolPolicy:
    """Allow/deny plus fail-closed mutation approval policy.

    Empty ``allow`` means every registered tool is allowed; ``deny``
    always wins. When ``require_approval_for_mutations`` is true, a
    tool without MCP ``readOnlyHint`` (i.e. a likely mutation) needs an
    explicit approval callback; if none is supplied the call is denied
    (safe for background/non-interactive runs).
    """

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    require_approval_for_mutations: bool = False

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

    def is_mutation(
        self, tool_def: ToolDefinition | None
    ) -> bool:
        return tool_def is not None and not tool_def.read_only

    def requires_approval(self, tool_def: ToolDefinition | None) -> bool:
        return self.require_approval_for_mutations and self.is_mutation(tool_def)
