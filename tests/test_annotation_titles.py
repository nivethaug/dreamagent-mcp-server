"""Directory requirement: every tool carries annotations.title."""
import asyncio

from conftest import _mods


def test_every_tool_has_annotation_title(live):
    server = _mods()[0]
    tools = asyncio.run(server.mcp.list_tools())
    assert len(tools) == 25
    for tool in tools:
        wire = tool.to_mcp_tool()
        assert wire.annotations.title == wire.title, wire.name
        assert wire.annotations.title, wire.name
        assert wire.annotations.readOnlyHint is not None, wire.name
