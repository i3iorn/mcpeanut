from __future__ import annotations

from peanut_mcp.client import MCPClient


class RecordingTransport:
    def __init__(self):
        self.closed = False

    def start(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def test_close_respects_verbose_false(capsys):
    """Regression lock (#18): close() accepted `verbose` and never
    read it, so the shutdown message printed regardless. The CLI
    computes `verbose=args.verbosity > 0` specifically to control
    this."""

    client = MCPClient(RecordingTransport(), name="srv")

    client.close(verbose=False)

    captured = capsys.readouterr()
    assert "Stopping MCP server" not in (captured.out + captured.err)


def test_close_still_reports_when_verbose(caplog):
    """peanut_mcp logs shutdown through peanut_logging instead of
    printing to the terminal (it must not depend on mcpeanut's
    Output singleton), so the message appears as a log record."""

    client = MCPClient(RecordingTransport(), name="srv")

    with caplog.at_level("INFO"):
        client.close(verbose=True)

    assert "Stopping MCP server 'srv'" in caplog.text


def test_close_always_closes_the_transport():

    transport = RecordingTransport()

    MCPClient(transport, name="srv").close(verbose=False)

    assert transport.closed is True


def test_stdio_transport_close_without_start_does_not_raise():
    """Regression lock: close() logged `self.name`, which never
    existed on StdioTransport, so it raised AttributeError before
    the process-is-None guard and leaked subprocesses on shutdown."""

    from peanut_mcp.transport import StdioTransport

    transport = StdioTransport(command="definitely-not-a-real-server", args=[], cwd=None)

    transport.close()
