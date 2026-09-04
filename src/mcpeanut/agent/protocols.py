from typing import TypedDict, Protocol, runtime_checkable

from mcpeanut.agent.config import Role


class ConversationMessage(TypedDict):
    role: Role
    content: str


class ProviderMessage(Protocol):
    def to_conversation_message(self) -> ConversationMessage: ...

class ProviderClient(Protocol):
    def chat(self, messages, tools) -> ProviderMessage: ...

@runtime_checkable
class ProviderConfig(Protocol):
    pass
