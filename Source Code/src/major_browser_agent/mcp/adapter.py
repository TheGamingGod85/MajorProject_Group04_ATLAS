"""
adapter.py — MCP adapter for ATLAS orchestration.

Routes the single high-level MCP tool (``atlas_run``) through the same
Planner/task-graph path the CLI and the Electron bridge use. There is no
MCP-specific execution machinery here: external callers never orchestrate the
internal browser or terminal backends, and approval policy is enforced exactly
as it is in chat.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from ..core import AtlasCore

logger = logging.getLogger(__name__)


def interactive_terminal_approver(action: str, detail: str) -> bool:
    """Fallback approver for a stdio MCP server on an interactive terminal.

    Fails closed: under a real stdio MCP client stdin is the protocol channel,
    not a keyboard, so this only prompts when stdin is a tty.
    """
    from .. import approval

    return approval.ask_console(action, detail) != "block"


class AtlasMCPAdapter:
    """
    Adapter between MCP tool calls and ATLAS orchestration.

    External callers see exactly one high-level operation — ``atlas_run`` — and
    it is routed through the same Planner/task-graph path the CLI and the
    Electron bridge use. There is deliberately no MCP-only execution machinery
    here: the adapter only decides *which* orchestration stack to hand the task
    to.

    Two construction modes:

      * ``AtlasMCPAdapter()`` — production. Builds the normal Session
        (Planner + AtlasCore + terminal executor) on first use.
      * ``AtlasMCPAdapter(core=...)`` — an already-built ``AtlasCore`` is used
        as the browser backend. This is the embedding/test seam; it still runs
        through the Planner's task graph, just with a single browser backend.
    """

    def __init__(
        self,
        core: Optional[AtlasCore] = None,
        approval_handler: Optional[Callable[[str, str], bool]] = None,
        auto_approve: bool = False,
        planner=None,
        session=None,
    ):
        self._core = core
        self._planner = planner
        self._session = session
        self._approval_handler = approval_handler
        self._auto_approve = auto_approve

    def _get_planner(self):
        """The Planner/task-graph orchestrator this adapter routes through."""
        if self._planner is not None:
            return self._planner

        if self._core is not None:
            # An injected core is the browser backend. No planner model is
            # needed: run() builds the graph deterministically from the task.
            from ..planner import Planner

            self._planner = Planner(executor=self._core, model=None)
            return self._planner

        # Production: converge on the same Session the CLI/bridge build, so the
        # model, browser core, and terminal backend exist exactly once.
        from ..main import Session, load_settings

        self._session = Session(load_settings())
        self._session._start()
        self._planner = self._session._planner
        return self._planner

    def run_task(
        self,
        task: str,
        environment: str = "browser",
        timeout: int = 300,
        max_iterations: int = 10,
    ) -> dict[str, Any]:
        """
        Execute a high-level task through the Planner/task graph.

        `environment` is accepted for API compatibility and is not used to
        orchestrate, except for an explicit `"desktop"`, which pins the task to
        the desktop backend. ATLAS routes every other subtask itself, so
        external agents never pick internal backends. Approval policy is
        enforced exactly as in chat — the handler passed here is threaded into
        every backend.
        """
        planner = self._get_planner()
        # An injected core is a browser-only backend, so say so explicitly
        # rather than letting the router guess and possibly pick a terminal
        # backend that does not exist in this embedding.
        plan = None
        if environment == "desktop":
            # Only an explicit request reaches the user's real desktop; the
            # router is never allowed to pick it from wording alone.
            plan = [{"task": task, "agent": "desktop"}]
        elif self._session is None and self._core is not None:
            plan = [{"task": task, "agent": "browser"}]
        return planner.run(
            task,
            max_iterations=max_iterations,
            approval_handler=self._approval_handler,
            plan=plan,
        )

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None
        elif self._planner is not None:
            self._planner.close()
        if self._core is not None:
            self._core.close()
        self._planner = None
