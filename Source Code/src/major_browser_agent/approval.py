"""Central approval policy for every execution backend.

One place answers three questions, so the browser, terminal and desktop
backends cannot drift apart:

* does this action need a prompt at all (and how risky is it),
* what exactly is the user being asked about (with secrets redacted),
* may an "allow for this chat" answer cover it.

Read-only browsing is silent. Anything that changes the page, the machine or a
window asks. The *arguments* matter, not just the tool: a click on a "Next"
link is ordinary input while a click on "Delete account" is destructive, and a
typed password is a secret that must not reach the prompt log. Only input-like
risks can be remembered for a chat; destructive, secret, focus-stealing and
launch actions are always asked one at a time.

This module also holds the request registry the bridge uses for in-flight
prompts. Approvals live in memory only: an id is unique to the process that
created it, answered exactly once, and unusable after a timeout, a cancel or a
restart. Nothing can replay an old yes.
"""

from __future__ import annotations

import json
import re
import secrets
import sys
import threading
from dataclasses import dataclass, field
from typing import Any

from rich.console import Console
from rich.prompt import Prompt

console = Console()

# Risk classes. The first group is safe to remember for one chat; the second
# is always one-at-a-time.
SAFE = "safe"
READ = "read"
INPUT = "input"
NETWORK = "network"
WRITE = "write"
INSTALL = "install"
UNKNOWN = "unknown"
CONSEQUENTIAL = "consequential"
DESTRUCTIVE = "destructive"
SECRET = "secret"
FOCUS = "focus"
LAUNCH = "launch"
PRIVILEGED = "privileged"

UNGANTABLE = frozenset({CONSEQUENTIAL, DESTRUCTIVE, SECRET, FOCUS, LAUNCH, PRIVILEGED})

EXPLANATIONS = {
    CONSEQUENTIAL: "This is a consequential action: it can spend money, send "
    "something, or change an account. It is asked one time only.",
    DESTRUCTIVE: "This is destructive: it can delete or overwrite something and "
    "cannot be undone. It is asked one time only.",
    SECRET: "This involves a secret (a password or credential). The value is "
    "hidden here and is asked one time only.",
    FOCUS: "This takes your keyboard focus for a moment.",
    LAUNCH: "This starts a program on your machine.",
}

#: Browser tools that only read the page. Anything not listed here is gated,
#: so a new tool added to the executor is prompted by default.
BROWSER_READ_ONLY = frozenset(
    {
        "open_web_browser",
        "read_page",
        "list_tabs",
        "wait_for_element",
        "wait_5_seconds",
        "hover_at",
        "scroll_document",
        "scroll_at",
        "task_complete",
        "needs_clarification",
    }
)

_SECRET_FIELD = re.compile(
    r"pass\s*word|passwd|passphrase|\bpin\b|cvv|cvc|card\s*(number|no)|"
    r"security\s*code|ssn|social\s*security|seed\s*phrase|api[\s_-]*key|"
    r"secret|token|credential",
    re.I,
)
_SECRET_KEY = re.compile(
    r"pass|secret|token|api[_-]?key|access[_-]?key|auth|cookie|session|"
    r"credential|card|cvv|pin|ssn",
    re.I,
)
_DESTRUCTIVE = re.compile(
    r"\b(delete|remove|erase|wipe|format|factory reset|uninstall|close account|"
    r"deactivate|revoke|discard|empty trash|clear all)\b",
    re.I,
)
_CONSEQUENTIAL = re.compile(
    r"\b(pay|buy|purchase|order|checkout|place order|confirm|send|transfer|"
    r"withdraw|donate|subscribe|upgrade|publish|post|share|approve|accept|"
    r"agree|install|book|reserve|submit|sign|upload|download|apply)\b",
    re.I,
)
_SECRET_VALUE = re.compile(
    r"(?:^|\s)(password|passwd|pwd|secret|token|api[_-]?key)\s*[=:]|"
    r"bearer\s+[a-z0-9._~+/=-]{8,}|"
    r"\b(?:sk-[a-z0-9_-]{10,}|ghp_[a-z0-9]{10,}|xox[bap]-[a-z0-9-]{10,}|"
    r"akia[0-9a-z]{12,})\b",
    re.I,
)
_CREDENTIAL_URL = re.compile(r"^[a-z][a-z0-9+.-]*://[^/\s@]+:[^/\s@]+@", re.I)
_TOKEN_PARAM = re.compile(r"[?&](token|key|secret|password|sig|auth|code)=", re.I)

_REDACTIONS = (
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}"), r"\1 ***"),
    (
        re.compile(
            r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|"
            r"auth|session|cookie|cvv|cvc|pin|ssn)(\s*[=:]\s*)(\"?)([^\s,;\"']+)"
        ),
        r"\1\2\3***",
    ),
    (
        re.compile(r"(?i)([?&](?:token|key|secret|password|sig|auth|code)=)([^&\s]+)"),
        r"\1***",
    ),
    (re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@"), r"\1***@"),
    (
        re.compile(
            r"\b(sk-[A-Za-z0-9_-]{10,}|ghp_[A-Za-z0-9]{10,}|"
            r"AKIA[0-9A-Z]{12,}|xox[bap]-[A-Za-z0-9-]{10,})"
        ),
        "***",
    ),
)


def redact(text: Any) -> str:
    """Mask credentials in free text. Never raises and never shortens it."""
    out = "" if text is None else str(text)
    for pattern, replacement in _REDACTIONS:
        out = pattern.sub(replacement, out)
    return out


def clip(text: Any, limit: int = 200) -> str:
    out = "" if text is None else str(text)
    return out if len(out) <= limit else out[: limit - 1] + "…"


def ungrantable(risk: str) -> bool:
    return (risk or "").lower() in UNGANTABLE


@dataclass(frozen=True)
class Gate:
    """What one action needs before it may run."""

    action: str
    required: bool
    risk: str = SAFE
    detail: str = ""
    explanation: str = ""
    scope: str = ""

    @property
    def grantable(self) -> bool:
        return self.required and not ungrantable(self.risk)


def _arg_text(tool: str, args: dict, risk: str) -> str:
    parts = []
    for key, value in args.items():
        if _SECRET_KEY.search(key) or (
            risk == SECRET and key in ("text", "value", "content")
        ):
            parts.append(f"{key}=***")
            continue
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, default=str)
        parts.append(f"{key}={clip(redact(value))}")
    return ", ".join(parts)


def _browser_scope(tool: str, args: dict) -> str:
    url = str(args.get("url") or "")
    if url:
        host = re.sub(r"^[a-z][a-z0-9+.-]*://", "", url, flags=re.I).split("/")[0]
        return f"browser:{tool}:{host.lower()}"
    return f"browser:{tool}"


def _browser_gate(tool: str, args: dict) -> Gate:
    if tool in BROWSER_READ_ONLY:
        return Gate(action=tool, required=False)

    blob = " ".join(
        str(args.get(key) or "")
        for key in ("target", "url", "text", "value", "keys", "checked")
    )
    risk = INPUT
    if tool in ("navigate", "open_new_tab", "search", "open_new_window"):
        risk = NETWORK
        url = str(args.get("url") or "")
        if _CREDENTIAL_URL.search(url) or _TOKEN_PARAM.search(url):
            risk = SECRET
    if tool in ("type_text_at", "type_into"):
        target = f"{args.get('target') or ''} {args.get('placeholder') or ''}"
        if _SECRET_FIELD.search(target) or _SECRET_VALUE.search(
            str(args.get("text") or "")
        ):
            risk = SECRET
    if tool in (
        "click_at",
        "click_element",
        "click_ref",
        "select_option",
        "set_checked",
    ):
        if _DESTRUCTIVE.search(blob):
            risk = DESTRUCTIVE
        elif _CONSEQUENTIAL.search(blob):
            risk = CONSEQUENTIAL
    if tool == "open_new_window":
        # Declining must open a tab instead of failing, so the tool asks itself.
        risk = DESTRUCTIVE

    return Gate(
        action=tool,
        required=True,
        risk=risk,
        detail=f"{tool}({_arg_text(tool, args, risk)})",
        explanation=EXPLANATIONS.get(risk, ""),
        scope=_browser_scope(tool, args),
    )


def classify(
    backend: str,
    tool: str,
    args: dict | None = None,
    *,
    risk: str = "",
    detail: str = "",
    scope: str = "",
    explanation: str = "",
) -> Gate:
    """The policy for one tool call, from its backend, tool name and arguments."""
    args = args or {}
    if backend == "browser":
        return _browser_gate(tool, args)

    # The terminal owns its own argument-aware classifier (os_permit); it only
    # needs the shared risk/grant rules, so it passes its verdict in.
    resolved = (risk or INPUT).lower()
    return Gate(
        action=tool,
        required=True,
        risk=resolved,
        detail=redact(detail or f"{tool}({_arg_text(tool, args, resolved)})"),
        explanation=explanation or EXPLANATIONS.get(resolved, ""),
        scope=scope or f"{backend}:{tool}",
    )


def ask_console(
    action: str, detail: str, *, risk: str = "", explanation: str = ""
) -> str:
    """Ask the person at the terminal. `block` when there is nobody to ask."""
    console.print(
        f"[bold yellow]Permission requested[/bold yellow] "
        f"({risk or 'action'}) · {action}\n{detail}"
    )
    if explanation:
        console.print(f"[dim]{explanation}[/dim]")
    if not sys.stdin or not sys.stdin.isatty():
        console.print("[red]No interactive terminal: blocked.[/red]")
        return "block"
    answer = Prompt.ask(
        "Allow once, for this chat, or block?",
        choices=["o", "c", "b"],
        default="b",
    )
    return {"o": "once", "c": "chat", "b": "block"}[answer]


@dataclass
class Pending:
    """One approval in flight. Answers are accepted exactly once."""

    id: str
    action: str
    detail: str
    risk: str = ""
    scope: str = ""
    explanation: str = ""
    decision: str = ""
    allow_all: bool = False
    answered: bool = False
    expired: bool = False
    cancelled: bool = False
    event: threading.Event = field(default_factory=threading.Event)

    def as_event(self) -> dict:
        return {
            "type": "approval_request",
            "id": self.id,
            "action": self.action,
            "detail": self.detail,
            "risk": self.risk,
            "scope": self.scope,
            "explanation": self.explanation,
        }


class ApprovalRegistry:
    """In-memory approvals for one process.

    Ids carry a per-process nonce, so a response from an earlier run (or a
    guessed id) matches nothing after a restart. `answer` accepts the first
    response only; duplicates, stale ids and post-cancel answers are ignored.
    """

    def __init__(self, timeout: float = 120.0) -> None:
        self.timeout = timeout
        self._pending: dict[str, Pending] = {}
        self._lock = threading.Lock()
        self._nonce = secrets.token_hex(4)
        self._seq = 0

    def open(
        self,
        action: str,
        detail: str,
        *,
        risk: str = "",
        scope: str = "",
        explanation: str = "",
    ) -> Pending:
        with self._lock:
            self._seq += 1
            pending = Pending(
                id=f"{self._nonce}-{self._seq}",
                action=action,
                detail=redact(detail),
                risk=risk,
                scope=scope,
                explanation=explanation,
            )
            self._pending[pending.id] = pending
        return pending

    def answer(
        self, request_id: Any, decision: str, *, allow_all: bool = False
    ) -> Pending | None:
        """Record the first answer for `request_id`; None if it is not live."""
        if decision not in ("once", "chat", "block"):
            decision = "block"
        with self._lock:
            pending = self._pending.get(str(request_id or ""))
            if pending is None or pending.answered or pending.event.is_set():
                return None
            pending.decision = decision
            pending.allow_all = bool(allow_all)
            pending.answered = True
        pending.event.set()
        return pending

    def wait(self, pending: Pending) -> str:
        """Block until answered, cancelled or timed out. Fails closed."""
        pending.event.wait(self.timeout)
        with self._lock:
            self._pending.pop(pending.id, None)
            if not pending.answered:
                pending.expired = True
                pending.decision = "block"
        return pending.decision or "block"

    def cancel_all(self) -> list[Pending]:
        """Deny everything still waiting (a stop or a session reset)."""
        with self._lock:
            waiting = [
                p
                for p in self._pending.values()
                if not p.answered and not p.event.is_set()
            ]
            for pending in waiting:
                pending.answered = True
                pending.cancelled = True
                pending.decision = "block"
        for pending in waiting:
            pending.event.set()
        return waiting
