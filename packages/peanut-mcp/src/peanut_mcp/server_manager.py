from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable

from .client import MCPClient
from .tool_result import MCPToolResult
from .config import ServerConfig
from peanut_logging import get_logger

_logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class _ToolOwner:
    """Which server a discovered tool belongs to, and its
    original (pre-namespacing) name on that server."""

    server_name: str
    original_name: str


LocalToolHandler = Callable[[dict[str, Any]], MCPToolResult]
"""A built-in (in-process) tool handler: arguments in, result out.

Registered via :meth:`MCPServerManager.register_local_tools` and
executed directly by the manager instead of being forwarded to an
MCP server — e.g. tools that answer questions about the host
process itself (daemon status, configuration), which no external
server could know."""


class MCPServerManager:
    """Starts, stops, and routes tool calls across multiple MCP servers."""

    def __init__(self) -> None:
        self._clients: dict[str, MCPClient] = {}
        self._tool_owners: dict[str, _ToolOwner] = {}
        self._failed_servers: set[str] = set()
        self._tool_cache: dict[str, list[dict[str, Any]]] = {}
        self._start_failures: list[tuple[str, str]] = []
        # Built-in tools, keyed by the logical server name they were
        # registered under. Kept apart from _clients/_tool_cache so a
        # load_servers() reload (which replaces every external
        # client) does not discard them.
        self._local_servers: dict[
            str, tuple[list[dict[str, Any]], dict[str, LocalToolHandler]]
        ] = {}
        self._local_handlers: dict[str, LocalToolHandler] = {}

    def load_servers(self, configs: list[ServerConfig]):
        if not configs:
            raise ValueError(
                "At least one MCP server must be configured."
            )

        names = [config.name for config in configs]

        duplicates = {
            name
            for name in names
            if names.count(name) > 1
        }

        if duplicates:
            raise ValueError(
                "Duplicate MCP server names configured: "
                + ", ".join(sorted(duplicates))
            )

        self._clients: dict[str, MCPClient] = {
            config.name: MCPClient.from_config(config)
            for config in configs
        }

        # A reload also resets which servers we believe healthy:
        # the failed set described the old configuration's clients,
        # which no longer exist.
        self._failed_servers = set()
        self._start_failures = []

        # Tool schemas are effectively immutable within a session,
        # but a load/reload replaces every client, so the cache must
        # be discarded.
        self._tool_cache = {}

    # --------------------------------------------------------
    # Introspection
    # --------------------------------------------------------

    @property
    def server_names(self) -> list[str]:
        return list(self._clients.keys())

    @property
    def start_failures(self) -> list[tuple[str, str]]:
        """``(server_name, error)`` pairs from the most recent
        :meth:`start`, empty when every server started cleanly (or
        start has not run since the last load). Retained so the
        host application can answer "which of my servers are
        actually up?" without re-deriving it from logs."""

        return list(self._start_failures)

    def register_local_tools(
        self,
        server_name: str,
        tools: list[dict[str, Any]],
        handlers: dict[str, LocalToolHandler],
    ) -> None:
        """Register built-in tools executed in-process.

        ``tools`` are MCP-shaped definitions (``name`` /
        ``description`` / ``inputSchema``) exactly as an external
        server would advertise them; ``handlers`` maps each tool
        name to its implementation. Local tools claim their names
        before external servers in :meth:`list_tools` (an external
        tool colliding with one is namespaced instead), are
        dispatched directly by :meth:`call_tool`, and survive
        :meth:`load_servers` reloads. Re-registering the same
        ``server_name`` replaces its previous tools.
        """

        tool_names = {
            tool.get("name")
            for tool in tools
            if isinstance(tool.get("name"), str)
        }
        handler_names = set(handlers)

        if tool_names != handler_names:
            raise ValueError(
                "Local tool definitions and handlers for server "
                f"{server_name!r} disagree: "
                f"definitions without handlers: "
                f"{sorted(str(n) for n in tool_names - handler_names)}, "
                f"handlers without definitions: "
                f"{sorted(handler_names - tool_names)}."
            )

        self._local_servers[server_name] = (list(tools), dict(handlers))
        # First registration wins a name, matching list_tools().
        self._local_handlers = {}
        for _tools, server_handlers in self._local_servers.values():
            for name, handler in server_handlers.items():
                self._local_handlers.setdefault(name, handler)

    # --------------------------------------------------------
    # Lifecycle
    # --------------------------------------------------------

    def start(self) -> list[tuple[str, str]]:
        """Start every configured server and perform its handshake.

        Servers are started in parallel: the total wall-clock time
        is approximately ``max(start times)`` instead of the sum,
        which matters when several servers each take a few seconds
        to launch. A server that fails to start is logged and
        excluded from further use, but does not abort the remaining
        servers. Returns a list of ``(server_name, error)`` pairs
        for the servers that did not start; it is empty when every
        server started cleanly.
        """

        _logger.info(
            "Starting MCP servers.",
            extra={
                "event": "mcp_servers_starting",
                "server_names": self.server_names,
            },
        )

        failures: list[tuple[str, str]] = []

        if not self._clients:
            self._failed_servers = set()
            self._start_failures = []
            _logger.info(
                "No external MCP servers configured; using built-in tools only.",
                extra={"event": "mcp_no_external_servers"},
            )
            return failures

        def _start_one(name: str, client: MCPClient) -> tuple[str, str | None]:
            try:
                client.start()
                client.initialize()
                return (name, None)
            except Exception as exc:
                return (name, str(exc))

        with ThreadPoolExecutor(
            max_workers=len(self._clients)
        ) as pool:
            futures = {
                pool.submit(_start_one, name, client): name
                for name, client in self._clients.items()
            }

            for future in as_completed(futures):
                name, error = future.result()

                if error is not None:
                    self._failed_servers.add(name)
                    failures.append((name, error))

                    _logger.exception(
                        "Failed to start/initialize MCP server '%s'",
                        name,
                    )

                    _logger.warning(
                        "MCP server '%s' failed to start (%s); "
                        "its tools will be unavailable.",
                        name,
                        error,
                    )

                else:
                    _logger.debug(
                        "MCP server started.",
                        extra={
                            "event": "mcp_server_started",
                            "server_name": name,
                        },
                    )

        if failures:
            _logger.error(
                "Some MCP servers failed to start.",
                extra={
                    "event": "mcp_servers_start_failed",
                    "failures": failures,
                },
            )

        self._start_failures = list(failures)

        return failures

    def close(self, *, verbose: bool = True) -> None:
        """Stop every configured server, best-effort."""

        for client in self._clients.values():

            if client.name in self._failed_servers:
                _logger.info(
                    "Skipping close for failed server '%s'",
                    client.name,
                    extra={"event": "mcp_server_close_skip"},
                )
                continue

            _logger.info(
                "Closing MCP server '%s'",
                client.name,
                extra={"event": "mcp_server_close_start", "server_name": client.name},
            )

            try:
                client.close(verbose=verbose)
                _logger.info(
                    "MCP server '%s' closed",
                    client.name,
                    extra={"event": "mcp_server_close_done", "server_name": client.name},
                )
            except Exception:
                _logger.debug(
                    "Ignoring error closing server '%s'",
                    client.name,
                    exc_info=True,
                )

    # --------------------------------------------------------
    # Tools
    # --------------------------------------------------------

    def list_tools(self) -> list[dict[str, Any]]:
        """
        List tools from every server, merged into one list.

        If two servers expose a tool with the same name, the
        first server to claim that name (in configuration
        order) keeps the bare name; later servers' colliding
        tools are exposed as ``<server>.<tool>`` instead, and a
        warning is printed to stderr.

        Results are cached per server: tool schemas are
        effectively immutable within a session, so a repeated
        call (e.g. after a model switch) avoids redundant
        network I/O.
        """

        self._tool_owners = {}

        aggregated: list[dict[str, Any]] = []

        # Built-in tools first: they answer questions about this
        # process (daemon status, configuration), so an external
        # server exposing a same-named tool is the one namespaced
        # as <server>.<tool> by the collision handling below.
        for server_name, (local_tools, _handlers) in self._local_servers.items():

            for raw_tool in local_tools:

                local_name = raw_tool.get("name")

                if not isinstance(local_name, str) or not local_name.strip():
                    continue

                if local_name in self._tool_owners:
                    _logger.warning(
                        "local tool '%s' from built-in server '%s' "
                        "collides with an already-registered local "
                        "tool; skipping it.",
                        local_name,
                        server_name,
                    )
                    continue

                self._tool_owners[local_name] = _ToolOwner(
                    server_name=server_name,
                    original_name=local_name,
                )

                aggregated.append(raw_tool)

        for server_name, client in self._clients.items():

            if server_name in self._failed_servers:
                continue

            if server_name in self._tool_cache:
                raw_tools = self._tool_cache[server_name]
            else:
                raw_tools = client.list_tools()
                self._tool_cache[server_name] = raw_tools

            for raw_tool in raw_tools:

                original_name = raw_tool.get("name")

                if (
                    not isinstance(original_name, str)
                    or not original_name.strip()
                ):
                    continue

                effective_name = original_name

                if effective_name in self._tool_owners:

                    effective_name = (
                        f"{server_name}.{original_name}"
                    )

                    _logger.warning(
                        "tool '%s' from server '%s' collides with an "
                        "already-registered tool of the same name; "
                        "exposing it as '%s'.",
                        original_name,
                        server_name,
                        effective_name,
                    )

                self._tool_owners[effective_name] = _ToolOwner(
                    server_name=server_name,
                    original_name=original_name,
                )

                if effective_name != original_name:
                    raw_tool = {
                        **raw_tool,
                        "name": effective_name,
                    }

                aggregated.append(raw_tool)

        _logger.info(
            "Listed tools from all MCP servers.",
            extra={
                "event": "mcp_tools_listed",
                "tool_count": len(aggregated),
                "server_names": self.server_names,
            },
        )

        return aggregated

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> MCPToolResult:
        """Route a tool call to whichever server registered it."""

        local_handler = self._local_handlers.get(name)

        if local_handler is not None:
            try:
                return local_handler(arguments)
            except Exception as exc:
                _logger.exception(
                    "Local tool '%s' raised an exception.",
                    name,
                    extra={"event": "local_tool_failed", "tool_name": name},
                )
                return MCPToolResult.error(
                    f"Internal tool '{name}' failed: {exc}"
                )

        owner = self._tool_owners.get(name)

        if owner is None:
            return MCPToolResult.error(
                f"Unknown MCP tool: {name}"
            )

        client = self._clients[owner.server_name]

        return client.call_tool(
            owner.original_name,
            arguments,
        )
