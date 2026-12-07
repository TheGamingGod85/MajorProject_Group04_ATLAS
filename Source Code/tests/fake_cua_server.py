"""A stand-in CUA driver for `test_desktop_client.py`.

Speaks the same MCP stdio protocol as `cua-driver mcp` and records its own
lifetime in a marker file, so the test can prove one process was reused and
then stopped.
"""

import atexit
import os
import sys

from mcp.server.mcpserver import MCPServer

_markers = sys.argv[1]


def _mark(line: str) -> None:
    with open(_markers, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


_mark(f"start {os.getpid()}")
atexit.register(_mark, "exit")

server = MCPServer("fake-cua")


@server.tool()
def ping(text: str) -> str:
    """Echo text back with a prefix."""
    return f"pong {text}"


@server.tool()
def fail() -> str:
    """Return an error to exercise is_error handling."""
    raise ValueError("deliberate failure")


if __name__ == "__main__":
    try:
        server.run()
    finally:
        _mark("bye")
