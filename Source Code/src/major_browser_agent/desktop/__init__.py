"""CUA Driver integration — native desktop/window control over its MCP server.

ATLAS keeps its own agent loop and approval model; the driver is only a tool
server. One long-lived `cua-driver mcp` process per session, started on the
first desktop action and stopped with the session.
"""

from .client import CuaClient, default_command
from .executor import DesktopExecutor
from .profile import DesktopProfile, detect

__all__ = ["CuaClient", "default_command", "DesktopExecutor", "DesktopProfile", "detect"]
