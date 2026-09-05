from __future__ import annotations

import json

import pytest

from mcpeanut.config import (
    RemoteServerConfig,
    StdioServerConfig,
    TcpServerConfig,
    load_server_configs,
)
from mcpeanut.mcp_client.client import MCPClient
from mcpeanut.mcp_client.transport import HttpTransport, StdioTransport, TCPTransport


def write_servers_file(tmp_path, servers):

    path = tmp_path / "servers.json"
    path.write_text(json.dumps({"servers": servers}))

    return path


def test_remote_entries_default_to_http(tmp_path):
    """type: "remote" must stay HTTP: it carries auth headers and a
    URL, neither of which the raw-TCP transport has room for."""

    path = write_servers_file(
        tmp_path,
        [
            {
                "type": "remote",
                "name": "search",
                "url": "https://example.com/mcp",
                "headers": {"Authorization": "Bearer x"},
            }
        ],
    )

    (config,) = load_server_configs(path)

    assert isinstance(config, RemoteServerConfig)
    assert config.url == "https://example.com/mcp"

    client = MCPClient.from_config(config)

    assert isinstance(client.transport, HttpTransport)
    assert client.transport.headers == {"Authorization": "Bearer x"}


def test_tcp_entries_are_opt_in(tmp_path):

    path = write_servers_file(
        tmp_path,
        [{"type": "tcp", "name": "internal", "host": "localhost", "port": 9000}],
    )

    (config,) = load_server_configs(path)

    assert isinstance(config, TcpServerConfig)
    assert (config.host, config.port) == ("localhost", 9000)

    client = MCPClient.from_config(config)

    assert isinstance(client.transport, TCPTransport)
    assert (client.transport.host, client.transport.port) == ("localhost", 9000)


def test_stdio_is_still_the_implicit_default(tmp_path):

    path = write_servers_file(
        tmp_path,
        [{"name": "local", "command": "python"}],
    )

    (config,) = load_server_configs(path)

    assert isinstance(config, StdioServerConfig)
    assert isinstance(
        MCPClient.from_config(config).transport, StdioTransport
    )


def test_tcp_config_rejects_an_out_of_range_port():

    with pytest.raises(ValueError, match="port"):
        TcpServerConfig(name="x", host="localhost", port=70000)


def test_unknown_server_type_is_rejected(tmp_path):

    path = write_servers_file(
        tmp_path,
        [{"type": "carrier-pigeon", "name": "x"}],
    )

    with pytest.raises(ValueError, match="Unknown server type"):
        load_server_configs(path)
