"""
events.py — observer for planner/Browser-Executor activity, progress, frames
and approval requests.

The CLI installs nothing (every call is a no-op). The Electron bridge installs
a sink so progress renders in the UI, and an approver so tool calls can wait
for the user's yes/no.

    set_sink(fn)        fn(event_dict)          — called for activity/status/view
    set_approver(fn)    fn(action, args) -> bool — called before risky tools
"""

from typing import Callable, Optional

_sink: Optional[Callable[[dict], None]] = None
_approver: Optional[Callable[[str, str], bool]] = None
_decision_approver: Optional[Callable[..., str]] = None


def set_sink(fn: Optional[Callable[[dict], None]]) -> None:
    global _sink
    _sink = fn


def set_approver(fn: Optional[Callable[[str, str], bool]]) -> None:
    global _approver
    _approver = fn


def set_decision_approver(fn: Optional[Callable[..., str]]) -> None:
    """Install an approver that can grant `once` / `chat` / `block`, not just yes/no."""
    global _decision_approver
    _decision_approver = fn


def get_approver() -> Optional[Callable[[str, str], bool]]:
    """The currently installed approver, or None. Lets a caller save/restore it."""
    return _approver


def get_decision_approver() -> Optional[Callable[..., str]]:
    return _decision_approver


def _emit(kind: str, **fields) -> None:
    if _sink is None:
        return
    try:
        _sink({"type": kind, **fields})
    except Exception:
        pass


def activity(text: str) -> None:
    """Report one line of planner/Browser-Executor progress. Never raises."""
    _emit("activity", text=text)


def status(state: str, text: str = "") -> None:
    """Report structured task state: running | step | completed | failed | stopped."""
    _emit("task_status", state=state, text=text)


def view(image_b64: str, url: str = "") -> None:
    """Report one browser frame (base64 PNG) for the live view pane."""
    _emit("screenshot", image=image_b64, url=url)


def model_switched(
    role: str, from_model: str, to_model: str, reason: str = ""
) -> None:
    """Notify observers that a provider model failed over (e.g. OpenRouter rate limit)."""
    _emit(
        "model_switched",
        role=role,
        from_model=from_model,
        to_model=to_model,
        reason=reason,
    )


def require_approval(action: str, detail: str) -> bool:
    """Ask the user before a risky tool runs. True = allowed.

    No approver installed (CLI) means allowed — the local CLI is interactive
    anyway; the gate exists for the UI, where the agent runs unattended.
    """
    if _approver is None:
        return True
    try:
        return bool(_approver(action, detail))
    except Exception:
        return False


def require_decision(
    action: str,
    detail: str,
    *,
    risk: str = "",
    scope: str = "",
    explanation: str = "",
) -> str:
    """Ask for a scoped decision: `once`, `chat`, or `block`.

    Fails closed: with no approver at all the answer is `block`. The browser
    path keeps using `require_approval`, whose yes/no maps to once/block.
    """
    meta = {"action": action, "detail": detail, "risk": risk, "scope": scope,
            "explanation": explanation}
    if _decision_approver is not None:
        try:
            decision = str(_decision_approver(**meta))
        except Exception:
            return "block"
        return decision if decision in ("once", "chat") else "block"
    if _approver is not None:
        try:
            return "once" if _approver(action, detail) else "block"
        except Exception:
            return "block"
    return "block"
