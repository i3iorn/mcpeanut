from __future__ import annotations

from mcpeanut.mcp_client.client import MCPClient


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


def test_close_still_reports_when_verbose(capsys, monkeypatch):
    """Two gates apply, and both must pass: `verbose` says the
    caller permits the message at all, and output.verbosity() then
    gates it on the current threshold. The message is emitted at
    level 1, so the threshold has to be at least 1."""

    from mcpeanut.output import output

    monkeypatch.setattr(output, "_verbosity", 1)

    client = MCPClient(RecordingTransport(), name="srv")

    client.close(verbose=True)

    captured = capsys.readouterr()
    assert "Stopping MCP server 'srv'" in (captured.out + captured.err)


def test_close_always_closes_the_transport():

    transport = RecordingTransport()

    MCPClient(transport, name="srv").close(verbose=False)

    assert transport.closed is True


def test_stdio_transport_close_without_start_does_not_raise():
    """Regression lock: close() logged `self.name`, which never
    existed on StdioTransport, so it raised AttributeError before
    the process-is-None guard and leaked subprocesses on shutdown."""

    from mcpeanut.mcp_client.transport import StdioTransport

    transport = StdioTransport(command="definitely-not-a-real-server", args=[], cwd=None)

    transport.close()
