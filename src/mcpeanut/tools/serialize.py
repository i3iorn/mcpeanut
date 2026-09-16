import json
from mcpeanut.mcp_client import MCPToolResult


def serialize_mcp_tool_result(result: MCPToolResult) -> str:
    """
    Serialize an MCP result into compact JSON suitable for model input.
    """

    return json.dumps(
        result.to_dict(),
        ensure_ascii=False,
        separators=(",", ":"),
    )
