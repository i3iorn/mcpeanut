from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from peanut_core.messages import (
    ConversationMessage,
    NeutralToolCall,
    assistant_message,
)
from peanut_tools import ToolDefinition
from peanut_mcp import MCPToolResult

# ============================================================
# Test doubles for the provider seam
# ============================================================
#
# These exist because `ProviderClient.chat` is provider-neutral:
# nothing here imports ollama, and no network is involved. That
# is the whole point of the adapter migration — before it, the
# runner loop could not be exercised without a live model.
#


@dataclass(frozen=True, slots=True)
class FakeMessage:
    """A scripted assistant reply. Satisfies ProviderMessage."""

    content: str = ""
    tool_calls: tuple[NeutralToolCall, ...] = ()

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    @property
    def is_empty(self) -> bool:
        return not self.content.strip()

    def to_conversation_message(self) -> ConversationMessage:
        return assistant_message(self.content, self.tool_calls)


@dataclass
class FakeCall:
    """One recorded invocation of FakeProvider.chat."""

    messages: tuple[ConversationMessage, ...]
    tools: tuple[ToolDefinition, ...]
    system: str | None


class FakeProvider:
    """A ProviderClient that replays scripted replies."""

    provider_name = "fake"

    def __init__(
        self,
        replies: Sequence[FakeMessage | BaseException],
        *,
        model: str = "fake-model",
    ) -> None:

        self._replies = list(replies)
        self._model = model
        self.calls: list[FakeCall] = []

    @property
    def model(self) -> str:
        return self._model

    def chat(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] = (),
        *,
        system: str | None = None,
    ) -> FakeMessage:

        self.calls.append(
            FakeCall(
                messages=tuple(messages),
                tools=tuple(tools),
                system=system,
            )
        )

        if not self._replies:
            raise AssertionError(
                "FakeProvider.chat called more times than it has "
                f"scripted replies ({len(self.calls)} calls)."
            )

        reply = self._replies.pop(0)

        # Scripting an exception instance (rather than a
        # FakeMessage) simulates a request-level provider failure
        # — a dropped connection, a timeout, a backend error —
        # rather than the model producing bad output.
        if isinstance(reply, BaseException):
            raise reply

        return reply


class StopOnReplyProvider(FakeProvider):
    """A FakeProvider that requests a stop right after every reply.

    Models the user pressing Escape just as a model call returns:
    the run then raises StopRequested at its next loop checkpoint
    instead of making another model call.
    """

    def __init__(self, stop, replies: Sequence[FakeMessage], **kwargs) -> None:
        super().__init__(replies, **kwargs)
        self.stop = stop

    def chat(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] = (),
        *,
        system: str | None = None,
    ) -> FakeMessage:
        reply = super().chat(messages, tools=tools, system=system)
        self.stop.request_stop()
        return reply


@dataclass
class FakeMCP:
    """An MCPToolCaller returning canned results by tool name.

    A name listed in `raises` raises that exception instead of
    returning a result — the shape ToolExecutor's own "don't
    repeat known failures" cache reacts to, since a returned
    error result (is_error=True) is a normal tool outcome, not a
    call_tool()-level failure.
    """

    results: dict[str, MCPToolResult] = field(default_factory=dict)
    raises: dict[str, BaseException] = field(default_factory=dict)
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    # Manager-shaped surface (load_servers/start/list_tools/
    # server_names) so AgentRunner.reload_servers() can run against
    # this fake: `tools` are the raw MCP-shaped definitions
    # list_tools() hands back.
    tools: list[dict[str, Any]] = field(default_factory=list)
    loaded_configs: list[Any] = field(default_factory=list)

    @property
    def server_names(self) -> list[str]:
        return [getattr(c, "name", str(c)) for c in self.loaded_configs]

    def load_servers(self, configs) -> None:
        self.loaded_configs = list(configs)

    def start(self):
        return []

    def list_tools(self):
        return list(self.tools)

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> MCPToolResult:

        self.calls.append((name, arguments))

        if name in self.raises:
            raise self.raises[name]

        if name not in self.results:
            return MCPToolResult.error(f"Unknown MCP tool: {name}")

        return self.results[name]


def text_result(text: str) -> MCPToolResult:
    """Build a successful MCPToolResult carrying one text block."""

    return MCPToolResult(
        content=[{"type": "text", "text": text}],
    )


def tool_def(
    name: str,
    description: str = "A test tool.",
) -> ToolDefinition:

    return ToolDefinition(
        name=name,
        description=description,
        input_schema={"type": "object", "properties": {}},
    )
