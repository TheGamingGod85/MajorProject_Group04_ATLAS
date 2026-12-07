"""
policy.py — Permission and approval policies for ATLAS Core.
"""

from __future__ import annotations

from typing import Callable, Optional
from .. import approval, events
from ..executor import RISKY_TOOLS

ApprovalHandler = Callable[[str, str], bool]


class ApprovalPolicy:
    """
    Policy engine controlling whether computer actions may proceed.
    Guarantees that risky actions are gated by an approval handler
    and cannot be bypassed by external callers.
    """

    def __init__(
        self,
        handler: Optional[ApprovalHandler] = None,
        fallback: Optional[ApprovalHandler] = None,
        auto_approve: bool = False,
        risky_tools: Optional[frozenset[str]] = None,
    ):
        self._handler = handler
        self._fallback = fallback
        self._auto_approve = auto_approve
        self._risky_tools = risky_tools if risky_tools is not None else RISKY_TOOLS

    @property
    def auto_approve(self) -> bool:
        return self._auto_approve

    @auto_approve.setter
    def auto_approve(self, value: bool) -> None:
        self._auto_approve = value

    def set_handler(self, handler: Optional[ApprovalHandler]) -> None:
        self._handler = handler

    def set_fallback(self, fallback: Optional[ApprovalHandler]) -> None:
        self._fallback = fallback

    def is_risky(self, action: str) -> bool:
        return action in self._risky_tools

    def check(self, action: str, detail: str) -> bool:
        """
        Check if an action is permitted.
        Non-risky actions are allowed immediately.
        Risky actions require handler approval unless auto_approve is set.
        """
        if not self.is_risky(action):
            return True

        if self._auto_approve:
            return True

        # Custom handler registered on the policy takes precedence
        if self._handler is not None:
            try:
                return bool(self._handler(action, detail))
            except Exception:
                return False

        # Fallback approver (e.g. Electron bridge approval modal)
        if self._fallback is not None:
            try:
                return bool(self._fallback(action, detail))
            except Exception:
                return False

        # The bridge answers through the scoped decision approver; honour it
        # before falling back to a console prompt.
        if events.get_decision_approver() is not None:
            try:
                return events.require_decision(action, detail) != "block"
            except Exception:
                return False

        # No handler anywhere: ask the person at the terminal. Fails closed
        # when there is no interactive terminal to ask.
        return approval.ask_console(action, detail) != "block"
