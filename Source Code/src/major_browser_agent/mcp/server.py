"""
server.py — MCP Server endpoint exposing ATLAS Core computer use.

Exposes a SINGLE high-level tool: `atlas_run`.
Internal browser actions (click_at, type_into, etc.) remain strictly private to ATLAS Core.
"""

from __future__ import annotations

import asyncio
import sys
from typing import Any, Optional

from mcp.server.mcpserver import MCPServer

from .adapter import AtlasMCPAdapter


def create_mcp_server(adapter: Optional[AtlasMCPAdapter] = None) -> MCPServer:
    """Create and configure the ATLAS MCP Server instance."""
    active_adapter = adapter or AtlasMCPAdapter()

    server = MCPServer(
        name="atlas",
        version="0.1.0",
        instructions="ATLAS Computer Use MCP Server. Provides the high-level 'atlas_run' tool for autonomous browser automation.",
    )

    @server.tool(
        name="atlas_run",
        description=(
            "Execute a high-level task across the browser and/or the local "
            "machine. ATLAS plans and routes the work itself (browser, "
            "terminal, or a dependent mix) and autonomously handles low-level "
            "actions and safety approvals. Returns a structured result with "
            "status, summary, final URL, and verification info."
        ),
    )
    async def atlas_run(
        task: str,
        environment: str = "browser",
        timeout: int = 300,
        max_iterations: int = 10,
    ) -> dict[str, Any]:
        """
        Run a high-level browser task through ATLAS Core.

        Args:
            task: Natural language goal to accomplish in the browser.
            environment: Execution environment (defaults to 'browser').
            timeout: Maximum timeout in seconds (default: 300).
            max_iterations: Maximum browser action steps permitted (default: 10).
        """
        # Execute the task in a thread pool since ATLAS Core uses synchronous Playwright
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: active_adapter.run_task(
                task=task,
                environment=environment,
                timeout=timeout,
                max_iterations=max_iterations,
            ),
        )

    return server


async def run_stdio():
    """Run the MCP server over standard I/O."""
    from .adapter import interactive_terminal_approver

    server = create_mcp_server(
        adapter=AtlasMCPAdapter(approval_handler=interactive_terminal_approver)
    )
    await server.run_stdio_async()


def main():
    try:
        asyncio.run(run_stdio())
    except (KeyboardInterrupt, SystemExit):
        sys.exit(0)


if __name__ == "__main__":
    main()
