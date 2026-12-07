"""
mcp — Model Context Protocol adapter and server for ATLAS Core.
"""

from .adapter import AtlasMCPAdapter
from .server import create_mcp_server

__all__ = ["AtlasMCPAdapter", "create_mcp_server"]
