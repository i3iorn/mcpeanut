from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
from typing import Any

from mcpeanut.config import MCP_TOOL_CALL_TIMEOUT
from mcpeanut.logging import get_logger

_logger = get_logger(__name__)


class StdioTransport:
    """
    Talks to a local MCP server over its stdin/stdout.

    A single background reader thread continuously drains
    stdout and demultiplexes responses by JSON-RPC id into
    per-request queues. This gives every send_request() call
    two things a naive blocking readline() loop can't:

    - A timeout: a hung/wedged server no longer blocks the
      whole process forever — the caller gets a clear timeout
      error back instead.
    - Safe concurrent use: the orchestrator can run independent
      steps in parallel and route several requests through the
      same stdio server without one call's response being read
      and discarded by another call's loop.
    """

    def __init__(
        self,
        command: str,
        args: list[str],
        cwd: str | None,
        timeout: float = MCP_TOOL_CALL_TIMEOUT,
    ) -> None:

        self.command = command
        self.args = args
        self.cwd = cwd
        self.timeout = timeout

        self.process: subprocess.Popen | None = None

        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[Any, queue.Queue] = {}

        self._reader_thread: threading.Thread | None = None
        self._reader_error: str | None = None

    # ----------------------------------------------------
    # Lifecycle
    # ----------------------------------------------------

    def start(self) -> None:

        if self.process is not None:
            return

        _logger.debug(
            "Launching stdio MCP server: command=%r args=%r cwd=%r",
            self.command, self.args, self.cwd,
        )

        try:
            self.process = subprocess.Popen(
                [self.command] + self.args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=sys.stderr,
                text=True,
                encoding="utf-8",
                cwd=self.cwd,
                bufsize=1,
            )
        except OSError:
            _logger.exception(
                "Failed to launch stdio MCP server: command=%r cwd=%r",
                self.command, self.cwd,
            )
            raise

        self._reader_thread = threading.Thread(
            target=self._read_loop,
            name=f"mcp-stdio-reader-{self.command}",
            daemon=True,
        )
        self._reader_thread.start()

    def close(self) -> None:
        _logger.info(
            "StdioTransport.close() started",
            extra={
                "event": "stdio_transport_close_start",
                "name": self.name,
                "pid": self.process.pid if self.process else None,
            },
        )


        if self.process is None:
            _logger.info(
                "StdioTransport.close() skipped: process is None",
                extra={"event": "stdio_transport_close_skip"},
            )
            return

        try:
            if self.process.stdin:
                self.process.stdin.close()
        except Exception:
            _logger.debug(
                "Ignoring error closing stdin for pid=%s",
                self.process.pid,
                exc_info=True,
            )

        # Force close stdout so the reader thread's readline()
        # unblocks immediately, then kill the process.
        _logger.info("StdioTransport.close() closing stdout/stderr", extra={"event": "stdio_transport_close_stdout"})
        try:
            if self.process.stdout:
                self.process.stdout.close()
        except Exception:
            pass

        try:
            if self.process.stderr:
                self.process.stderr.close()
        except Exception:
            pass

        # Graceful termination first, then forceful kill.
        _logger.info("StdioTransport.close() terminating process", extra={"event": "stdio_transport_close_terminate"})
        try:
            self.process.terminate()
            self.process.wait(timeout=0.5)
        except Exception:
            pass

        _logger.info("StdioTransport.close() killing process", extra={"event": "stdio_transport_close_kill"})
        try:
            self.process.kill()
            self.process.wait(timeout=0.5)
        except Exception:
            pass

        process_ref = self.process
        self.process = None

        _logger.info("StdioTransport.close() joining reader thread", extra={"event": "stdio_transport_close_join"})
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=1)
            self._reader_thread = None

        _logger.info(
            "StdioTransport.close() completed",
            extra={"event": "stdio_transport_close_done"},
        )

    # ----------------------------------------------------
    # Background reader
    # ----------------------------------------------------

    def _read_loop(self) -> None:
        """
        Runs on a dedicated thread for the process's lifetime.

        Every line is parsed as one JSON-RPC message and routed
        to whichever send_request() call is waiting on that
        message's id. Unsolicited/unmatched messages (stray
        notifications, or a response whose caller already timed
        out and stopped waiting) are logged and dropped.
        """

        process = self.process

        if process is None or process.stdout is None:
            self._fail_all_pending("MCP server stdout is unavailable.")
            return

        try:

            while True:

                line = process.stdout.readline()

                if not line:

                    return_code = process.poll()

                    message = (
                        "MCP server stopped responding."
                        if return_code is None
                        else "MCP server exited unexpectedly "
                        f"(return code: {return_code})."
                    )

                    self._fail_all_pending(message)
                    return

                line = line.strip()

                if not line:
                    continue

                # TRACE, not DEBUG: this fires once per line for
                # the process's whole lifetime — potentially many
                # times a second during a busy orchestration run —
                # so even DEBUG would flood the log. Enable
                # --log-level TRACE only when tracing the raw
                # wire traffic itself is what you need.
                _logger.trace(
                    "Read line from MCP server stdout.",
                    extra={
                        "event": "stdio_transport_line_read",
                        "command": self.command,
                        "line": line,
                    },
                )

                try:
                    response = json.loads(line)
                except json.JSONDecodeError:
                    _logger.warning(
                        "MCP server returned invalid JSON, "
                        "discarding line: %.200r", line,
                    )
                    continue

                if not isinstance(response, dict) or "id" not in response:
                    # JSON-RPC notification; nothing to route it to.
                    continue

                self._dispatch(response["id"], response)

        except Exception:
            _logger.exception(
                "Stdio reader thread for '%s' crashed", self.command
            )
            self._fail_all_pending(
                "MCP server reader thread crashed unexpectedly."
            )

    def _dispatch(self, request_id: Any, response: dict[str, Any]) -> None:

        with self._pending_lock:
            target = self._pending.pop(request_id, None)

        if target is None:
            _logger.debug(
                "Dropping unmatched/late MCP response for id=%s",
                request_id,
            )
            return

        target.put(("ok", response))

    def _fail_all_pending(self, message: str) -> None:

        self._reader_error = message

        with self._pending_lock:
            waiters = list(self._pending.values())
            self._pending.clear()

        for waiter in waiters:
            waiter.put(("error", message))

    # ----------------------------------------------------
    # JSON-RPC
    # ----------------------------------------------------

    def _write(
        self,
        message: dict[str, Any],
    ) -> None:

        if self.process is None:
            raise RuntimeError(
                "MCP server is not running."
            )

        if self.process.stdin is None:
            raise RuntimeError(
                "MCP server stdin is unavailable."
            )

        data = json.dumps(
            message,
            separators=(",", ":"),
        )

        # Serialize writes: two concurrent tool calls (e.g. from
        # parallel orchestration steps sharing one server) must
        # never interleave their JSON onto the same pipe.
        with self._write_lock:
            self.process.stdin.write(data + "\n")
            self.process.stdin.flush()

    def send_notification(
        self,
        message: dict[str, Any],
    ) -> None:

        self._write(message)

    def send_request(
        self,
        message: dict[str, Any],
    ) -> dict[str, Any]:

        if self._reader_error is not None:
            raise RuntimeError(self._reader_error)

        request_id = message.get("id")

        response_queue: queue.Queue = queue.Queue(maxsize=1)

        with self._pending_lock:
            self._pending[request_id] = response_queue

        try:
            self._write(message)
        except Exception:
            with self._pending_lock:
                self._pending.pop(request_id, None)
            raise

        try:
            status, payload = response_queue.get(timeout=self.timeout)

        except queue.Empty:

            with self._pending_lock:
                self._pending.pop(request_id, None)

            raise RuntimeError(
                f"MCP server did not respond within {self.timeout:g}s "
                f"(request id: {request_id}). The call was abandoned; "
                "the server may still be processing it."
            )

        if status == "error":
            raise RuntimeError(payload)

        return payload
