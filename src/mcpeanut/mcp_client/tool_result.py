from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class MCPToolResult:
    """The result of an MCP `tools/call` invocation."""

    content: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    is_error: bool = False
    error_message: str | None = None

    @classmethod
    def from_response(
        cls,
        response: dict[str, Any],
    ) -> MCPToolResult:
        """Create a tool result from a JSON-RPC `tools/call` response."""

        result = response.get(
            "result",
            {},
        )

        if not isinstance(result, dict):
            result = {}

        # Some MCP tool servers (including mcp_playground) signal
        # a tool-level failure with a bare {"error": "..."} result
        # rather than the {"content": [...], "isError": true}
        # convention. Recognize both shapes so a real tool error
        # never gets silently treated as an empty success.
        bare_error = result.get("error")

        if isinstance(bare_error, str) and bare_error.strip():
            return cls(
                content=[],
                metadata={},
                is_error=True,
                error_message=bare_error,
            )

        content = result.get(
            "content",
            [],
        )

        if not isinstance(content, list):
            content = []

        metadata = result.get(
            "metadata",
            {},
        )

        if not isinstance(metadata, dict):
            metadata = {}

        is_error = bool(
            result.get(
                "isError",
                False,
            )
        )

        error_message = None

        if is_error:
            error_message = cls._flatten(
                content
            ) or "The tool reported an error."

        return cls(
            content=content,
            metadata=metadata,
            is_error=is_error,
            error_message=error_message,
        )

    @classmethod
    def error(
        cls,
        message: str,
    ) -> MCPToolResult:
        """Create an error result not produced by the MCP server itself."""

        return cls(
            is_error=True,
            error_message=message,
        )

    @staticmethod
    def _flatten(
        content: list[dict[str, Any]],
    ) -> str:

        parts: list[str] = []

        for block in content:

            if not isinstance(block, dict):
                continue

            if block.get("type") != "text":
                continue

            parts.append(
                str(block.get("text", ""))
            )

        return "\n".join(parts)

    @property
    def text(self) -> str:
        """Flatten the text content blocks into a single string."""

        if self.is_error:
            return self.error_message or ""

        return self._flatten(
            self.content
        )

    def to_dict(self) -> dict[str, Any]:
        """Render the result for inclusion in a model-facing message."""

        if self.is_error:
            return {
                "error": (
                    self.error_message
                    or "The tool call failed."
                ),
            }

        return {
            "content": self.content,
            "metadata": self.metadata,
        }
