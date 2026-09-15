from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from mcpeanut.agent.messages import ConversationMessage, NeutralToolCall
from mcpeanut.agent.providers.config import ProviderConfig
from mcpeanut.agent.tools import ToolDefinition


# ============================================================
# The provider seam
# ============================================================
#
# Two Protocols describe everything the runner and the
# orchestration stages need from a model backend. Anything an
# adapter exposes beyond these is its own business and must not
# be reached for from provider-neutral code.
#
# Neither Protocol is @runtime_checkable on purpose: a
# structural isinstance() only checks that attributes exist, not
# that they have the right signature, so it buys confidence it
# cannot justify. The factory in mcpeanut.runner.providers is the
# enforcement point instead.
#


class ProviderMessage(Protocol):
    """One assistant reply, as returned by a provider adapter.

    Adapters keep their own richer representation; this is the
    part the runner loop is allowed to depend on.
    """

    @property
    def content(self) -> str:
        """The reply's text, empty when it is a pure tool call."""
        ...

    @property
    def tool_calls(self) -> Sequence[NeutralToolCall]:
        """Tools the model asked to run, in the order requested."""
        ...

    @property
    def has_tool_calls(self) -> bool:
        ...

    @property
    def is_empty(self) -> bool:
        """True when there is no usable text content."""
        ...

    def to_conversation_message(self) -> ConversationMessage:
        """Render this reply as a neutral conversation message."""
        ...


class ProviderClient(Protocol):
    """A model backend the runner can talk to."""

    def __init__(self, config: ProviderConfig) -> None: ...

    @property
    def config(self) -> ProviderConfig: ...
    @property
    def model(self) -> str: ...
    @property
    def models(self) -> list[str]: ...

    def chat(
        self,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition],
        *,
        system: str | None = None,
    ) -> ProviderMessage:
        """Send one turn and return the model's reply.

        `system` is passed out of band rather than as a message
        so that adapters can place it wherever their API wants
        it: prepended as a system message (Ollama, OpenAI) or
        supplied as a top-level parameter (Anthropic).

        `tools` are neutral definitions; rendering them into a
        provider's tool schema is the adapter's job.
        """
        ...
