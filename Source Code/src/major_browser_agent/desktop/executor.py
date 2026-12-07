"""
desktop/executor.py — the desktop executor: an observe → act → verify loop over Cua Driver.

Same shape as `TerminalExecutor`: one task per call, a fresh message history, a
persistent backend, and a structured result the Planner can format. The backend
is a single `cua-driver mcp` process that is started on the first action and
reused for the rest of the session, so RAM is paid once.

What this file guarantees, and why:

  * **Observe before acting.** A window action is refused unless that window was
    just read, and an `element_token` must exist in *that* snapshot. Point
    clicks are refused when no accessible element sits under the point, so a
    guessed coordinate can no longer hit window background and look like a
    click.
  * **Verify after acting.** Every action is graded against the driver's
    `effect` and a re-read of the window. "Nothing changed" is a failure, not a
    success, and the new tree is handed back so the next attempt is grounded in
    reality.
  * **Recover within a budget, then stop.** A failed action records its exact
    signature: repeating it verbatim is refused. Three failed actions end the
    task with a failure report instead of letting the model poke at the UI
    until `max_iterations`.
  * **Know the whole desktop, but own one window.** `list_windows` is folded
    into a registry keyed by `(pid, window_id)`, so closed or reused ids are
    detected, a new window (usually a dialog) is announced, and a user who
    switches apps is noticed instead of being mistaken for the agent's own
    focus change. The task's target window survives all of that.
  * **Never assume foreground ownership.** Background delivery is the default.
    Foreground input and `bring_to_front` are separate, separately approved
    escalations carrying the `focus` risk.

Mutating actions go through the same approval gate as the shell: a chat grant
is scoped to one application (pid), so approving Word does not approve the
user's terminal.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from rich.console import Console
from rich.table import Table

from .. import approval, events
from .client import CuaClient
from .profile import DesktopProfile, detect
from .windows import Observation, Space, WindowRegistry

console = Console()

#: Tree text beyond this is trimmed: a large Electron tree is megabytes, and the
#: model only needs the rows near what it is about to act on.
MAX_TREE_CHARS = 12000

#: A read older than this is not ground truth any more: the user may have
#: typed, clicked or closed something in between.
SNAPSHOT_TTL = 90.0

#: Minimized windows can still expose a tree, but it has to be read *now*: a
#: stale read of a minimized window is how background actions silently no-op.
MINIMIZED_TTL = 15.0

#: Screenshots go to the model when it accepts images. 1280 keeps one frame
#: near 40–80 KB of base64 instead of a multi-megabyte 4K capture.
MAX_IMAGE_DIM = 1280

#: A launched app can take seconds to own a window (and a UWP app can report
#: `pid 0` until its frame exists), so wait instead of reporting "no window".
LAUNCH_WAIT = 15.0
LAUNCH_POLL = 0.25

#: Failed desktop actions allowed per task before the run stops.
RECOVERY_BUDGET = 3

DESKTOP_SYSTEM_PROMPT = """\
You operate the user's real desktop through Cua Driver: applications, windows,
accessibility trees, mouse and keyboard.

{profile}

Work in one loop: observe → understand → act → verify → recover. Every action
starts from a fresh reading of the window it targets.

1. Discover. list_windows shows every top-level window with pid, window_id,
   bounds and flags: TARGET is the window your task is about, "user focus" is
   the window the user is looking at. set_target records the window you are
   working on; it survives the user switching apps.
2. Observe. get_window_state(pid, window_id) returns the accessibility tree
   with element_token handles, the window bounds and a snapshot_id. When your
   model accepts images the screenshot is attached to that read; otherwise the
   user sees it in the view pane.
3. Act by token. Prefer element_token over x,y. A point click is refused when
   no accessible element sits at that point, and the refusal lists the nearest
   elements — use one of those tokens instead of guessing again.
4. Verify. Every action answers with the driver's effect (confirmed, partial,
   unverifiable, suspected_noop, refused), the fresh snapshot and whether the
   tree changed. Only "confirmed" or "the window state changed" is progress.
   "did NOT change" means the action failed.
5. Recover. A failure returns the new tree and refuses to repeat the identical
   call, because repeating a no-op is what turns one miss into ten. Choose a
   different token or a different approach. Three failed actions end the task
   with a failure report — do not keep poking.
6. Stale handles. Every new snapshot invalidates older element tokens; the
   tool refuses them. Re-read instead of reusing a token.
7. Background first, never steal focus. Background delivery leaves the user's
   focus alone. foreground=true and bring_to_front move that focus, ask for
   permission first, and are refused where the session cannot do them. If the
   user switches to another app, keep working in your target window in the
   background unless the task is impossible without focus.
8. Windows that appear on their own are usually dialogs. An UNEXPECTED DIALOG
   or NEW WINDOW notice means inspect that window with get_window_state before
   continuing; it may be blocking the window you meant to act on.
9. A blocked action is never retried: report it and stop.
10. Never touch Cua Driver's own process, and do not kill or close an
    application unless the task explicitly requires it.

Finish with task_complete(summary) describing the observed end state, or
needs_clarification(question) when you genuinely cannot proceed.
"""

#: Model families known to accept image input. This is a name heuristic, used
#: only when the model exposes no capability profile.
_VISION_HINTS = (
    "gpt-4o",
    "gpt-4.1",
    "gpt-5",
    "o3",
    "o4",
    "claude-3",
    "claude-4",
    "claude-sonnet",
    "claude-opus",
    "gemini",
    "qwen-vl",
    "qwen2-vl",
    "llava",
    "pixtral",
    "glm-4v",
    "vision",
)


def _fingerprint(tree) -> int:
    """Stable hash of a window's content for before/after comparison.

    `element_token` is excluded: the driver mints new handles for every
    snapshot, so hashing them would make every re-read look like a change.
    """
    if isinstance(tree, list):
        canonical = [
            (
                {k: v for k, v in el.items() if k not in ("element_token", "depth")}
                if isinstance(el, dict)
                else el
            )
            for el in tree
        ]
    else:
        canonical = tree
    return hash(json.dumps(canonical, sort_keys=True, ensure_ascii=False, default=str))


def supports_vision(model) -> bool:
    """Whether a screenshot may be attached to this model's tool results.

    `ATLAS_DESKTOP_VISION=1|0` overrides. Otherwise a provider capability
    profile decides, and failing that the model name.
    """
    override = os.getenv("ATLAS_DESKTOP_VISION", "").strip().lower()
    if override in ("1", "true", "yes", "on"):
        return True
    if override in ("0", "false", "no", "off"):
        return False
    profile = getattr(model, "profile", None)
    if isinstance(profile, dict) and "image_inputs" in profile:
        return bool(profile["image_inputs"])
    name = " ".join(
        str(getattr(model, attribute, "") or "")
        for attribute in ("model_name", "model")
    ).lower()
    return any(hint in name for hint in _VISION_HINTS)


class DesktopExecutor:
    """Executes one desktop task per call through one persistent CUA process."""

    #: Set by the Planner per run so a parallel task cannot hijack approvals.
    _approver = None
    _grants: set[tuple[str, str]] = set()

    def __init__(
        self,
        model: BaseChatModel,
        client: CuaClient | None = None,
        approver=None,
        profile: DesktopProfile | None = None,
    ):
        self._model = model
        self._client = client or CuaClient()
        self._owns_client = client is None
        self._approver = approver
        self._profile = profile or detect()
        self._grants = set()
        self._stop = threading.Event()

        #: Every top-level window the driver last reported, keyed by
        #: (pid, window_id) — the only identity the platform gives us.
        self._registry = WindowRegistry()
        #: What each window's last read proved: tokens, frames, tree hash.
        self._contexts: dict[tuple[int, int], Observation] = {}
        #: The window this task is about, from set_target / first observation.
        self._target: tuple[int, int] | None = None
        #: Foreground as of the last sync, and the window this run raised.
        self._foreground: tuple[int, int] | None = None
        self._agent_focus: tuple[int, int] | None = None
        #: When this run last delivered input, to tell an app's own dialog from
        #: a human switching apps.
        self._acted_at = 0.0
        #: Telemetry: how often the user moved focus under us this task.
        self._user_focus_changes = 0
        #: Recovery state: failed signatures and the actions left to spend.
        self._failures = 0
        self._failed_calls: dict[tuple[str, str], int] = {}
        self._abort = ""
        #: Last screenshot from an observation, for the model's tool result.
        self._last_image: tuple[str, str] | None = None
        #: Driver verdicts for the actions of the current task.
        self._verification_checks: list[dict] = []
        self._vision = supports_vision(model)

        self._tools = self._build_tools()
        self._model_with_tools = (
            self._model.bind_tools(self._tools) if self._model is not None else None
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @property
    def profile(self) -> DesktopProfile:
        return self._profile

    def close(self) -> None:
        """Stop the driver process. Called from Planner/Session shutdown."""
        if not getattr(self, "_owns_client", True):
            return
        try:
            self._client.stop()
        except Exception as exc:  # teardown must not raise on shutdown
            console.print(f"[yellow]CUA driver close failed: {exc}[/yellow]")

    def clear_grants(self) -> None:
        """Drop chat-scoped approvals (a chat change must not inherit them)."""
        self._grants.clear()

    def request_stop(self) -> None:
        self._stop.set()

    def clear_stop(self) -> None:
        self._stop.clear()

    # ------------------------------------------------------------------
    # Approvals
    # ------------------------------------------------------------------

    def request_decision(
        self,
        action: str,
        detail: str,
        *,
        risk: str = "",
        scope: str = "",
        explanation: str = "",
    ) -> str:
        """`once`, `chat`, or `block`. Fails closed without an approver."""
        if events.get_decision_approver() is not None:
            return events.require_decision(
                action, detail, risk=risk, scope=scope, explanation=explanation
            )
        approver = getattr(self, "_approver", None)
        if approver is not None:
            try:
                return "once" if approver(action, detail) else "block"
            except Exception:
                return "block"
        return self._ask_cli(action, detail, risk=risk, explanation=explanation)

    def _ask_cli(
        self, action: str, detail: str, *, risk: str = "", explanation: str = ""
    ) -> str:
        return approval.ask_console(action, detail, risk=risk, explanation=explanation)

    def _authorize(
        self,
        action: str,
        detail: str,
        *,
        risk: str,
        scope: str,
        explanation: str = "",
    ) -> tuple[bool, str]:
        for grant, grant_risk in self._grants:
            if grant_risk == risk and (scope == grant or scope.startswith(grant + ":")):
                return True, "granted"
        decision = self.request_decision(
            action,
            approval.redact(detail),
            risk=risk,
            scope=scope,
            explanation=explanation,
        )
        if decision == "chat" and scope and not approval.ungrantable(risk):
            # Approving an action in one window of an app covers that app, not
            # every app the agent can reach — and never a different risk.
            self._grants.add(
                (
                    scope.rsplit(":", 1)[0] if scope.count(":") >= 2 else scope,
                    risk,
                )
            )
        return decision in ("once", "chat"), decision

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run_task(self, task: str, max_iterations: int = 10) -> dict:
        """Run one desktop task to completion and return a structured result."""
        if not self._profile.available:
            reason = self._profile.reason or "no desktop session"
            events.status("failed", f"Desktop control unavailable: {reason}")
            return {
                "status": "failed",
                "summary": f"Desktop control is unavailable: {reason}",
                "milestones": [],
                "clarification_question": None,
                "error": "DesktopUnavailable",
            }
        try:
            self._client.start()
        except Exception as exc:
            events.status("failed", str(exc))
            return {
                "status": "failed",
                "summary": str(exc),
                "milestones": [],
                "clarification_question": None,
                "error": "CuaDriverUnavailable",
            }

        # A task starts with a clean recovery budget and no inherited focus
        # belief: the foreground is re-baselined on the first sync.
        self._failures = 0
        self._failed_calls.clear()
        self._abort = ""
        self._target = None
        self._user_focus_changes = 0
        self._foreground = None
        self._agent_focus = None
        self._acted_at = 0.0
        self._last_image = None
        self._verification_checks: list[dict] = []

        messages: list[BaseMessage] = [
            SystemMessage(
                content=DESKTOP_SYSTEM_PROMPT.format(profile=self._profile.as_text())
            ),
            HumanMessage(content=task),
        ]
        tool_map = {t.name: t for t in self._tools}
        milestones: list[str] = []

        events.status("running", task)

        for _ in range(max_iterations):
            if self._stop.is_set():
                return self._stopped_result(milestones)
            with console.status("Desktop-Executor: thinking…", spinner="dots"):
                response = self._model_with_tools.invoke(messages)
            if self._stop.is_set():
                return self._stopped_result(milestones)
            messages.append(response)

            if not response.tool_calls:
                events.status("failed", "Stopped without completing the task.")
                return {
                    "status": "failed",
                    "summary": response.content
                    or "Desktop-Executor stopped without completing the task.",
                    "milestones": milestones,
                    "clarification_question": None,
                    "verification": {
                        "kind": "desktop",
                        "checks": self._verification_checks,
                    },
                }

            for tc in response.tool_calls:
                name = tc["name"]
                args = tc["args"] or {}

                arg_str = ", ".join(f"{k}={v}" for k, v in args.items())
                table = Table(expand=True, show_header=True, header_style="bold")
                table.add_column("Desktop-Executor", style="dim", ratio=1)
                table.add_column("Tool", style="cyan", ratio=1)
                table.add_row(response.content or "", f"{name}({arg_str})")
                console.print(table)
                if response.content:
                    events.activity(f"Desktop-Executor: {response.content}")
                events.activity(f"Desktop-Executor → {name}({arg_str})")
                events.status("step", f"{name}({arg_str})")

                if name in ("task_complete", "needs_clarification"):
                    milestones.append(name)
                    if name == "task_complete":
                        summary = args.get("summary", "Task completed.")
                        events.status("completed", summary)
                    return {
                        "status": "success",
                        "summary": summary,
                        "milestones": milestones,
                        "clarification_question": None,
                        "verification": {
                            "kind": "desktop",
                            "checks": self._verification_checks,
                        },
                    }
                    question = args.get("question", "")
                    events.status("clarification", question)
                    return {
                        "status": "needs_clarification",
                        "summary": question,
                        "milestones": milestones,
                        "clarification_question": question,
                        "verification": {
                            "kind": "desktop",
                            "checks": self._verification_checks,
                        },
                    }

                entry = tool_map.get(name)
                result = (
                    entry.invoke(args)
                    if entry is not None
                    else f"Unknown tool '{name}'."
                )
                messages.append(
                    ToolMessage(
                        content=self._tool_content(name, str(result)),
                        tool_call_id=tc["id"],
                    )
                )

                if self._abort:
                    # Recovery is out of budget: stop here rather than let the
                    # model keep poking at a window that is not responding.
                    events.status("failed", self._abort)
                    return {
                        "status": "failed",
                        "summary": self._abort,
                        "milestones": milestones,
                        "clarification_question": None,
                        "error": "RecoveryExhausted",
                        "verification": {
                            "kind": "desktop",
                            "checks": self._verification_checks,
                        },
                    }

        events.status("failed", f"Reached max iterations ({max_iterations}).")
        return {
            "status": "failed",
            "summary": (
                f"Reached max iterations ({max_iterations}) without completing "
                "the task."
            ),
            "milestones": milestones,
            "clarification_question": None,
            "verification": {"kind": "desktop", "checks": self._verification_checks},
        }

    def _tool_content(self, name: str, text: str):
        """Attach the last screenshot to a window read when the model can see it.

        Screenshots used to be published to the UI and dropped before reaching
        the model. The image is the same base64 the view pane got, so nothing
        is re-captured; it is only passed through when the model accepts images.
        """
        if (
            not self._vision
            or self._last_image is None
            or name not in ("get_window_state", "get_desktop_state")
        ):
            return text
        mime, data = self._last_image
        return [
            {"type": "text", "text": text},
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{data}"},
            },
        ]

    def _stopped_result(self, milestones: list[str]) -> dict:
        events.status("stopped", "Stopped by the user.")
        return {
            "status": "stopped",
            "summary": "Stopped by the user.",
            "milestones": milestones,
            "clarification_question": None,
            "verification": {"kind": "desktop", "checks": self._verification_checks},
        }

    # ------------------------------------------------------------------
    # Driver plumbing
    # ------------------------------------------------------------------

    def _call(self, name: str, args: dict) -> dict:
        try:
            return self._client.call(name, args)
        except Exception as exc:
            return {
                "tool": name,
                "text": f"{name} failed: {type(exc).__name__}: {exc}",
                "structured": {},
                "images": [],
                "is_error": True,
            }

    def _render(self, result: dict) -> str:
        """Driver output as text the model can act on."""
        structured = result.get("structured") or {}
        text = result.get("text") or ""
        lines = [text] if text else []

        snapshot = structured.get("snapshot_id")
        elements = structured.get("elements")
        space = Space.from_structured(structured)
        if isinstance(elements, list) and elements:
            lines.append(
                f"snapshot_id={snapshot} elements={len(elements)} "
                f"complete={structured.get('elements_complete')}"
            )
            if structured.get("window_bounds"):
                lines.append(
                    "window_bounds="
                    + json.dumps(structured["window_bounds"], ensure_ascii=False)
                )
            lines.append(
                "element points below are window-local screenshot pixels — "
                "pass them as x,y unchanged; they are NOT screen coordinates"
            )
            lines.append(self._format_elements(elements, space))
        elif structured.get("tree_markdown"):
            lines.append(str(structured["tree_markdown"]))

        if structured.get("degraded"):
            lines.append(
                f"degraded={structured.get('degraded_reason') or 'accessibility tree empty'}"
            )
        if structured.get("truncated"):
            lines.append(f"truncated={structured.get('truncation_reason') or 'yes'}")
        if structured.get("escalation"):
            lines.append(
                "escalation=" + json.dumps(structured["escalation"], ensure_ascii=False)
            )
        if structured.get("status") == "satisfied" or structured.get("predicates"):
            lines.append(
                "predicates="
                + json.dumps(structured.get("predicates"), ensure_ascii=False)[:2000]
            )
        if structured.get("effect"):
            lines.append(
                "effect="
                + str(structured.get("effect"))
                + (
                    " route=" + str(structured.get("route"))
                    if structured.get("route")
                    else ""
                )
            )
        if result.get("images"):
            size = ""
            if structured.get("screenshot_width") and structured.get(
                "screenshot_height"
            ):
                size = (
                    f" {structured['screenshot_width']}x"
                    f"{structured['screenshot_height']}"
                )
            lines.append(f"screenshot=yes{size} ({len(result['images'])} image(s))")

        rendered = "\n".join(lines) or "(no output)"
        return rendered[:MAX_TREE_CHARS]

    def _format_elements(self, elements: list, space: Space | None = None) -> str:
        """One line per element: token, role, label, and where to click.

        Frames arrive in screen coordinates and clicks take window-local
        screenshot pixels, so the frame is converted here. Printing the raw
        screen coordinate is what made the model click into blank area.
        """
        out = []
        for el in elements:
            if not isinstance(el, dict):
                continue
            token = el.get("element_token") or "-"
            parts = [
                f"{'  ' * min(int(el.get('depth') or 0), 8)}[{token}] {el.get('role') or ''}"
            ]
            label = el.get("label")
            if label:
                parts.append(json.dumps(str(label)))
            value = el.get("value")
            if value:
                parts.append(f"value={json.dumps(str(value))}")
            frame = el.get("frame")
            local = space.local(frame) if space is not None else None
            if local is not None:
                x, y, w, h = local
                parts.append(f"@ click {x},{y} {w}x{h}")
            elif isinstance(frame, dict):
                x = int(float(frame.get("x") or 0))
                y = int(float(frame.get("y") or 0))
                w = int(float(frame.get("w") or 0))
                h = int(float(frame.get("h") or 0))
                if space is not None:
                    parts.append(
                        f"@ screen {x},{y} {w}x{h} (outside this window; "
                        "use the element_token)"
                    )
                else:
                    parts.append(
                        f"@ screen {x},{y} {w}x{h} (not clickable; "
                        "re-read for a window-local point)"
                    )
            if el.get("enabled") is False:
                parts.append("disabled")
            out.append(" ".join(parts))
        return "\n".join(out)

    def _publish(self, result: dict, url: str = "") -> None:
        for image in result.get("images") or []:
            events.view(image, url)

    # ------------------------------------------------------------------
    # Observation and window contexts
    # ------------------------------------------------------------------

    def _image_from(self, result: dict) -> tuple[str, str] | None:
        structured = result.get("structured") or {}
        for image in structured.get("images") or []:
            if isinstance(image, dict) and image.get("data_base64"):
                return (
                    str(image.get("mime_type") or "image/png"),
                    str(image["data_base64"]),
                )
        for data in result.get("images") or []:
            if isinstance(data, str) and data:
                return "image/png", data
        return None

    def _observe_result(
        self, pid: int, window_id: int, result: dict
    ) -> Observation | None:
        """Record a `get_window_state` result as this window's grounding."""
        structured = result.get("structured") or {}
        elements = structured.get("elements")
        if not isinstance(elements, list):
            elements = []
        tree = elements or structured.get("tree_markdown") or []
        tokens: dict[str, dict] = {}
        for el in elements:
            if isinstance(el, dict) and el.get("element_token"):
                tokens[str(el["element_token"])] = el
        degraded = ""
        if structured.get("degraded"):
            degraded = str(
                structured.get("degraded_reason") or "accessibility tree empty"
            )
        bounds = structured.get("window_bounds")
        image = self._image_from(result)
        observation = Observation(
            snapshot_id=str(structured.get("snapshot_id") or ""),
            fingerprint=_fingerprint(tree),
            elements=elements,
            tokens=tokens,
            bounds=bounds if isinstance(bounds, dict) else {},
            space=Space.from_structured(structured),
            degraded=degraded,
            image=image,
        )
        self._contexts[(pid, window_id)] = observation
        # Always replace: a text-only read must not inherit an older window's
        # screenshot and attach it to the model's tool result.
        self._last_image = image
        if image:
            events.view(image[1], f"cua://{pid}/{window_id}")
        if self._target is None:
            self._target = (pid, window_id)
        return observation

    def _observe(
        self,
        pid: int,
        window_id: int,
        *,
        screenshot: bool = True,
        query: str = "",
    ) -> dict:
        args: dict = {
            "pid": pid,
            "window_id": window_id,
            "include_screenshot": screenshot,
            "max_image_dimension": MAX_IMAGE_DIM,
        }
        if query:
            args["query"] = query
        result = self._call("get_window_state", args)
        self._observe_result(pid, window_id, result)
        return result

    def _describe(self, pid: int, window_id: int) -> str:
        ref = self._registry.get((pid, window_id))
        if ref is not None:
            return ref.describe()
        label = f"pid {pid}" + (f", window {window_id}" if window_id else "")
        return label

    def _capability(self, kind: str) -> str:
        """Refuse a delivery shape the session cannot do, before the driver fails."""
        if kind == "activation" and not self._profile.activation:
            return (
                "REFUSED (platform limit): this desktop session cannot focus or "
                f"raise a window on request. {self._profile.reason}"
            )
        if kind == "semantic" and not self._profile.semantic_background:
            return (
                "REFUSED (platform limit): accessibility actions are unavailable "
                f"in this session. {self._profile.reason}"
            )
        if kind == "raw" and not self._profile.raw_background:
            return (
                "REFUSED (platform limit): this session cannot send raw input to "
                "a window the user is not focused on. Use an element_token "
                "(accessibility) action instead, or retry with foreground=true "
                f"(the user is asked first). {self._profile.reason}"
            )
        return ""

    def _point_problem(
        self, ctx: Observation, pid: int, window_id: int, x: int, y: int
    ) -> str:
        """Refuse a point that cannot land on anything clickable.

        Click coordinates are window-local screenshot pixels; element frames
        are screen coordinates. Comparing them directly is the bug that sent
        clicks a window-width off, so the point is mapped back to screen space
        before hit-testing. Only elements the driver can invoke count: a
        container frame covers the whole window and proves nothing.
        """
        space = ctx.space
        if space is None:
            # No bounds in this read: the coordinate spaces cannot be related,
            # so refusing would be a guess. The verification step still grades
            # whatever the click did.
            return ""
        if not space.covers(x, y):
            return (
                f"OUTSIDE WINDOW: ({x},{y}) is not inside "
                f"{self._describe(pid, window_id)}, whose clickable area is "
                f"{int(space.width)}x{int(space.height)} pixels. x,y are "
                "window-local screenshot pixels, not screen coordinates — use "
                "the `@ click x,y` values from get_window_state, or an "
                "element_token."
            )
        actionable = []
        for el in ctx.elements:
            if not (el.get("actions") and isinstance(el.get("frame"), dict)):
                continue
            local = space.local(el["frame"])
            if local is not None:
                actionable.append(local)
        if not actionable:
            # Nothing invokable in the tree inside this window (canvas, video,
            # custom-drawn — or a helper window whose tree belongs to another
            # window): a point click is the only route, so let it through and
            # verify.
            return ""
        for left, top, w, h in actionable:
            if left <= x <= left + w and top <= y <= top + h:
                return ""
        nearest = self._registry.nearest(ctx.elements, x, y, space)
        return (
            f"BLANK AREA: no invokable element sits at ({x},{y}) in "
            f"{self._describe(pid, window_id)}, so this click would land on "
            "window background and do nothing. Nearest elements: "
            + (nearest or "none in the current tree")
            + ". Use one of those element_token values, or a point inside a "
            "listed element's `@ click x,y` frame."
        )

    def _grounding(self, name: str, args: dict, pid: int, window_id: int) -> str:
        """Everything that must be true of the *state* before acting."""
        ctx = self._contexts.get((pid, window_id))
        if ctx is None or not ctx.snapshot_id:
            return (
                "OBSERVE FIRST: call get_window_state(pid=%d, window_id=%d) and "
                "use the element tokens it returns." % (pid, window_id)
            )
        age = time.monotonic() - ctx.observed_at
        if age > SNAPSHOT_TTL:
            return (
                f"STALE OBSERVATION: the last read of "
                f"{self._describe(pid, window_id)} is {int(age)}s old. Call "
                "get_window_state again before acting — the window may have "
                "changed under you."
            )
        token = str(args.get("element_token") or "")
        if token and token not in ctx.tokens:
            return (
                f"STALE element_token: {token} is not in snapshot "
                f"{ctx.snapshot_id} of {self._describe(pid, window_id)}. Every "
                "read mints new tokens — re-read the window and use a token from "
                "the new snapshot."
            )
        if ctx.degraded and token:
            return (
                f"DEGRADED TREE: {ctx.degraded}. Element actions cannot be "
                "trusted here — re-read, try verify_state, or use a window-local "
                "point that sits on a listed element."
            )
        x, y = args.get("x"), args.get("y")
        if (
            name in ("click", "type_text", "scroll")
            and not token
            and isinstance(x, int)
            and isinstance(y, int)
            and x >= 0
            and y >= 0
        ):
            problem = self._point_problem(ctx, pid, window_id, x, y)
            if problem:
                return problem
        ref = self._registry.get((pid, window_id))
        if ref is not None and ref.minimized and age > MINIMIZED_TTL:
            return (
                f"WINDOW MINIMIZED: {self._describe(pid, window_id)} is "
                "minimized, so a stale read is not proof it can still react. "
                "Re-read it now; raise it only if the task needs the user's "
                "focus (bring_to_front asks first)."
            )
        return ""

    # ------------------------------------------------------------------
    # Window registry, focus and dialogs
    # ------------------------------------------------------------------

    def _sync(self, result: dict, pid_filter: int = 0) -> dict:
        structured = result.get("structured") or {}
        # An empty list is a real answer ("nothing is open"), not a missing one.
        if "windows" not in structured and "_legacy_windows" not in structured:
            return {"opened": [], "closed": [], "known": False}
        change = self._registry.sync(structured, pid_filter=pid_filter)
        change["known"] = True
        return change

    def _refresh(
        self,
        target: tuple[int, int] | None = None,
        result: dict | None = None,
        *,
        pid_filter: int = 0,
    ):
        """Re-sync the window list; report focus changes, dialogs and closures.

        Returns `(notices, fatal)` where `fatal` refuses an action on a window
        the driver no longer has.
        """
        if result is None:
            result = self._call("list_windows", {})
        # Windows present on the first sync are the baseline, not new arrivals.
        first_sync = not self._registry.known_any()
        change = self._sync(result, pid_filter=pid_filter)
        if not change.get("known"):
            return "", ""

        notices: list[str] = []
        focus = self._registry.foreground()
        if focus is not None:
            moved = self._foreground is not None and focus.key != self._foreground
            if moved:
                target_text = (
                    f" Your target {self._describe(*target)} is still open."
                    if target and self._registry.get(target) is not None
                    else ""
                )
                if focus.key == self._agent_focus:
                    notices.append(f"Focus moved to {focus.describe()} by this task.")
                elif time.monotonic() - self._acted_at < 3.0:
                    notices.append(
                        "FOCUS MOVED after your last action: the foreground is "
                        f"now {focus.describe()}. This is usually the app "
                        "opening a dialog — inspect it before continuing."
                    )
                else:
                    self._user_focus_changes += 1
                    notices.append(
                        "FOCUS CHANGED by the user: the foreground window is now "
                        f"{focus.describe()}.{target_text} Keep working in your "
                        "target window with element_token actions; do not raise "
                        "it unless the task truly needs it."
                    )
            elif self._foreground is None and target and focus.key != target:
                # First sync: never assume the agent owns the foreground.
                notices.append(
                    "USER FOCUS ELSEWHERE: the foreground window is "
                    f"{focus.describe()}, not your target "
                    f"{self._describe(*target)}. Work in the background and do "
                    "not raise your window unless the task requires it."
                )
            self._agent_focus = None
            self._foreground = focus.key

        for key in change["closed"]:
            self._contexts.pop(key, None)
            if key == target:
                self._target = None if self._target == key else self._target
                notices.append(
                    f"TARGET WINDOW CLOSED: {self._describe(*key)} is gone. "
                    "list_windows and set_target the window you still need "
                    "before acting."
                )

        for key in change["opened"]:
            if first_sync:
                continue
            ref = self._registry.get(key)
            if ref is None:
                continue
            kind = "UNEXPECTED DIALOG" if ref.is_dialog else "NEW WINDOW"
            notices.append(
                f"{kind}: {ref.describe()} appeared. Inspect it with "
                "get_window_state before acting on your target — it may be "
                "covering or blocking it."
            )

        fatal = ""
        if (
            target
            and self._registry.knows(target)
            and self._registry.get(target) is None
        ):
            fatal = (
                f"WINDOW GONE: {self._describe(*target)} is no longer open "
                "(closed or replaced). Call list_windows to re-resolve it; do "
                "not reuse its window_id."
            )
        return "\n".join(notices), fatal

    def _with_notices(self, notices: str, text: str) -> str:
        return f"{notices}\n{text}" if notices else text

    # ------------------------------------------------------------------
    # Recovery budget
    # ------------------------------------------------------------------

    def _budget_line(self) -> str:
        left = max(RECOVERY_BUDGET - self._failures, 0)
        return (
            f"Recovery: {self._failures}/{RECOVERY_BUDGET} failed desktop "
            f"actions used, {left} left before this task stops."
        )

    def _record_failure(self, name: str, args: dict, detail: str) -> str:
        signature = (name, json.dumps(args, sort_keys=True, default=str))
        self._failures += 1
        self._failed_calls[signature] = self._failures
        if self._failures >= RECOVERY_BUDGET:
            self._abort = (
                f"Stopped after {self._failures} failed desktop actions "
                f"without a verified success. Last failure: {name} — {detail}"
            )
            return (
                "RECOVERY EXHAUSTED: stopping this task instead of repeating "
                f"actions that do not work. {self._abort}"
            )
        return (
            "RECOVERY: the action did not take effect. The window was re-read, "
            "so pick a different element_token or approach from the fresh tree. "
            + self._budget_line()
        )

    def _repeat_refusal(self, name: str, args: dict) -> str:
        self._failures += 1
        if self._failures >= RECOVERY_BUDGET:
            self._abort = (
                f"Stopped after {self._failures} failed desktop actions without "
                f"a verified success. The last attempt repeated {name} that had "
                "already failed."
            )
            return (
                "RECOVERY EXHAUSTED: the same action was retried after it "
                f"failed. {self._abort}"
            )
        return (
            "REPEAT REFUSED: this exact action already failed, and repeating it "
            "will fail the same way. Use the fresh snapshot and choose a "
            "different element_token, or a different approach. " + self._budget_line()
        )

    # ------------------------------------------------------------------
    # Action → verify → recover
    # ------------------------------------------------------------------

    def _verify(
        self,
        name: str,
        result: dict,
        pid: int,
        window_id: int,
        before: int | None,
    ) -> tuple[str, str]:
        """Grade one action: `(verdict, text)`."""
        rendered = self._render(result)
        structured = result.get("structured") or {}
        code = structured.get("code") or (structured.get("error") or {}).get("code")
        if result.get("is_error") or code:
            if code == "background_unavailable":
                return (
                    "escalate",
                    rendered
                    + "\nBackground delivery is unavailable for this target. Retry "
                    "the SAME action with foreground=true — that asks the user for "
                    "permission and briefly focuses the window.",
                )
            return "error", rendered

        effect = str(structured.get("effect") or "")
        if effect == "confirmed":
            return (
                "confirmed",
                rendered + "\nVerified: the driver confirmed the change.",
            )
        if effect == "refused":
            return (
                "refused",
                rendered
                + "\nREFUSED by the driver: it will not deliver this input. Do "
                "not retry it — find another route or report the limit.",
            )

        if not pid or not window_id:
            return (
                "changed",
                rendered + "\nUnverified: no window to check the result against.",
            )

        # Re-read the window: fresh AX tree and a fresh screenshot, so both the
        # next decision and the user's view start from what is really there.
        fresh = self._observe(pid, window_id, screenshot=True)
        ctx = self._contexts.get((pid, window_id))
        if fresh.get("is_error") or ctx is None or not ctx.snapshot_id:
            return (
                "noop",
                rendered + f"\nVERIFY FAILED: {self._describe(pid, window_id)} could "
                "not be re-read after the action, so nothing proves it worked. "
                "Call list_windows to re-resolve the window.",
            )
        changed = None if before is None else (ctx.fingerprint != before)
        latest = ctx.snapshot_id if ctx else "?"

        if changed:
            return (
                "changed",
                rendered
                + f"\nUnverified by the driver (effect={effect}), but the window "
                f"state changed. Fresh snapshot_id={latest}.",
            )
        if changed is False:
            return (
                "noop",
                rendered
                + f"\nUNVERIFIED: the window state did NOT change after {name} "
                f"(effect={effect}). It probably had no effect — re-read the tree "
                "and pick a different target, do not repeat it blindly. "
                f"Fresh snapshot_id={latest}.",
            )
        return (
            "changed",
            rendered + f"\nUnverified (effect={effect}). Re-read the window before the "
            "next action.",
        )

    def _execute(
        self,
        name: str,
        args: dict,
        *,
        pid: int,
        window_id: int,
        risk: str,
        detail: str = "",
        semantic: bool = False,
        foreground: bool = False,
        activation: bool = False,
        verify: bool = True,
    ) -> str:
        """One grounded, approved, verified window action."""
        if activation:
            kind = "activation"
        elif foreground:
            kind = "" if self._profile.activation else "activation"
        else:
            kind = "semantic" if semantic else "raw"
        refusal = self._capability(kind)
        if refusal:
            return refusal

        problem = self._grounding(name, args, pid, window_id)
        if problem:
            return problem

        scope = f"desktop:{pid}:{window_id}" if window_id else f"desktop:{pid}"
        effect_risk = "focus" if (foreground or activation) else risk
        allowed, _decision = self._authorize(
            f"{name} — {self._describe(pid, window_id)}",
            detail or f"{name}({json.dumps(args, ensure_ascii=False)})",
            risk=effect_risk,
            scope=scope,
            explanation=(
                "This action takes the user's keyboard focus for a moment."
                if effect_risk == "focus"
                else ""
            ),
        )
        if not allowed:
            return (
                "BLOCKED by the user: do not retry this action. Report what you "
                "were trying to do and stop."
            )

        signature = (name, json.dumps(args, sort_keys=True, default=str))
        if signature in self._failed_calls:
            text = self._repeat_refusal(name, args)
            return text

        notices, fatal = self._refresh((pid, window_id))
        if fatal:
            return self._with_notices(notices, fatal)

        ctx = self._contexts.get((pid, window_id))
        before = ctx.fingerprint if ctx is not None else None
        result = self._call(name, args)
        self._acted_at = time.monotonic()
        self._publish(result)
        if not verify:
            if activation and window_id and not result.get("is_error"):
                self._agent_focus = (pid, window_id)
            return self._with_notices(notices, self._render(result))

        verdict, text = self._verify(name, result, pid, window_id, before)
        self._verification_checks.append(
            {
                "action": name,
                "kind": "desktop",
                "status": {
                    "confirmed": "verified",
                    "changed": "verified",
                    "noop": "failed",
                    "error": "failed",
                    "refused": "failed",
                }.get(verdict, "inconclusive"),
                "detail": verdict,
            }
        )
        if verdict in ("noop", "error"):
            text += "\n" + self._record_failure(
                name, args, self._describe(pid, window_id)
            )
        elif verdict in ("confirmed", "changed"):
            self._failures = 0
            self._failed_calls.clear()
        return self._with_notices(notices, text)

    def _action(
        self,
        name: str,
        args: dict,
        *,
        pid: int,
        window_id: int,
        risk: str,
        foreground: bool = False,
        detail: str = "",
        verify: bool = True,
        mark_focus: bool = False,
    ) -> str:
        """A driver call that is not grounded in one window's tree (launch, kill, raise)."""
        if foreground:
            kind = "" if self._profile.activation else "activation"
        else:
            kind = ""
        refusal = self._capability(kind)
        if refusal:
            return refusal
        scope = f"desktop:{pid}:{window_id}" if window_id else f"desktop:{pid}"
        allowed, _decision = self._authorize(
            f"{name} — {self._describe(pid, window_id)}",
            detail or f"{name}({json.dumps(args, ensure_ascii=False)})",
            risk="focus" if (foreground or mark_focus) else risk,
            scope=scope,
        )
        if not allowed:
            return (
                "BLOCKED by the user: do not retry this action. Report what you "
                "were trying to do and stop."
            )
        result = self._call(name, args)
        self._acted_at = time.monotonic()
        self._publish(result)
        if mark_focus and window_id and not result.get("is_error"):
            # Remember that *this* run moved the focus, so the next window sync
            # reports "by this task" instead of blaming the user.
            self._agent_focus = (pid, window_id)
        if not verify:
            return self._render(result)
        return self._verify(name, result, pid, window_id, None)[1]

    def _wait_for_window(self, pid: int, name: str) -> str:
        """A launched app is not ready when the call returns — wait for a window."""
        deadline = time.monotonic() + LAUNCH_WAIT
        started = time.monotonic()
        while time.monotonic() < deadline and not self._stop.is_set():
            result = self._call("list_windows", {})
            self._sync(result)
            found = (
                self._registry.windows_for(pid)
                if pid
                else self._registry.matching(name)
            )
            if found:
                ref = found[0]
                waited = time.monotonic() - started
                self._target = self._target or ref.key
                return (
                    f"\nWindow ready after {waited:.1f}s: {ref.describe()}. "
                    "Read it with get_window_state before acting."
                )
            time.sleep(LAUNCH_POLL)
        return (
            f"\nNo window for {name!r} after {int(LAUNCH_WAIT)}s. Startup can be "
            "slow; call list_windows later instead of assuming it failed."
        )

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def _build_tools(self) -> list:
        executor = self

        @tool
        def list_apps() -> str:
            """List running and installed applications with their pids."""
            return executor._render(executor._call("list_apps", {}))

        @tool
        def list_windows(pid: int = 0, on_screen_only: bool = False) -> str:
            """List top-level windows with pid, window_id, bounds and flags
            (TARGET, user focus, minimized, dialog). Pass pid to filter."""
            args: dict = {"on_screen_only": on_screen_only}
            if pid:
                args["pid"] = pid
            result = executor._call("list_windows", args)
            notices, _fatal = executor._refresh(
                executor._target, result=result, pid_filter=pid
            )
            rows = executor._registry.rows(
                executor._target,
                executor._foreground,
            )
            if not rows:
                return executor._with_notices(notices, executor._render(result))
            target = (
                f"target: {executor._describe(*executor._target)}"
                if executor._target
                else "no target window yet — set_target or read a window"
            )
            body = "\n".join(rows) + f"\n{target}"
            return executor._with_notices(notices, body)

        @tool
        def set_target(pid: int, window_id: int) -> str:
            """Mark the window this task is about. It survives the user
            switching apps and other windows opening."""
            executor._target = (pid, window_id)
            return (
                f"Target set to {executor._describe(pid, window_id)}. Read it "
                "with get_window_state if you have not already."
            )

        @tool
        def get_window_state(
            pid: int, window_id: int, include_screenshot: bool = True, query: str = ""
        ) -> str:
            """Read one window: accessibility tree with element_token handles,
            window bounds and (by default) a screenshot. This is the
            observation step — call it before acting on a window."""
            result = executor._observe(
                pid,
                window_id,
                screenshot=include_screenshot,
                query=query,
            )
            text = executor._render(result)
            if executor._target == (pid, window_id):
                text += "\nThis is your target window."
            return text

        @tool
        def get_desktop_state() -> str:
            """Capture the whole screen (no accessibility tree). Use only when a
            window cannot be identified; window actions need a window_id."""
            result = executor._call(
                "get_desktop_state", {"max_image_dimension": MAX_IMAGE_DIM}
            )
            image = executor._image_from(result)
            if image:
                executor._last_image = image
                events.view(image[1], "cua://desktop")
            return executor._render(result)

        @tool
        def verify_state(pid: int, window_id: int, expect: list) -> str:
            """Check predicates against a window and return satisfied,
            unsatisfied or unknown. `expect` is a list of objects such as
            [{"element": {"selector": {"role": "button", "label_contains": "Save"},
            "exists": true}}] or [{"window": {"exists": true}}]."""
            result = executor._call(
                "verify_state", {"pid": pid, "window_id": window_id, "expect": expect}
            )
            return executor._render(result)

        @tool
        def click(
            pid: int,
            window_id: int,
            element_token: str = "",
            x: int = -1,
            y: int = -1,
            button: str = "left",
            count: int = 1,
            foreground: bool = False,
        ) -> str:
            """Click an element (element_token) or a window-local point (x,y).
            Points that no accessible element covers are refused.
            Background by default; foreground=true only after the driver says
            background is unavailable."""
            args: dict = {
                "pid": pid,
                "window_id": window_id,
                "button": button,
                "count": count,
                "delivery_mode": "foreground" if foreground else "background",
            }
            if element_token:
                args["element_token"] = element_token
            if x >= 0 and y >= 0:
                args["x"], args["y"] = x, y
            return executor._execute(
                "click",
                args,
                pid=pid,
                window_id=window_id,
                risk="input",
                foreground=foreground,
                semantic=bool(element_token),
                detail=f"Click {element_token or f'({x},{y})'} {button} x{count} in "
                f"{executor._describe(pid, window_id)} · "
                f"{'foreground' if foreground else 'background'}",
            )

        @tool
        def type_text(
            pid: int,
            window_id: int,
            text: str,
            element_token: str = "",
            x: int = -1,
            y: int = -1,
            foreground: bool = False,
        ) -> str:
            """Type text into a field (element_token) or the focused element of
            the window (x,y to focus a field first)."""
            args: dict = {
                "pid": pid,
                "window_id": window_id,
                "text": text,
                "delivery_mode": "foreground" if foreground else "background",
            }
            if element_token:
                args["element_token"] = element_token
            if x >= 0 and y >= 0:
                args["x"], args["y"] = x, y
            return executor._execute(
                "type_text",
                args,
                pid=pid,
                window_id=window_id,
                risk="input",
                foreground=foreground,
                semantic=bool(element_token),
                detail=f"Type {len(text)} characters into "
                f"{executor._describe(pid, window_id)}",
            )

        @tool
        def press_key(
            pid: int,
            window_id: int,
            key: str,
            modifiers: list[str] | None = None,
            element_token: str = "",
            foreground: bool = False,
        ) -> str:
            """Press one key (return, tab, escape, up, f5, a, …) optionally with
            modifiers ["ctrl","shift","alt","win"]."""
            args: dict = {
                "pid": pid,
                "window_id": window_id,
                "key": key,
                "delivery_mode": "foreground" if foreground else "background",
            }
            if modifiers:
                args["modifiers"] = modifiers
            if element_token:
                args["element_token"] = element_token
            return executor._execute(
                "press_key",
                args,
                pid=pid,
                window_id=window_id,
                risk="input",
                foreground=foreground,
                semantic=bool(element_token),
                detail=f"Press {key} {modifiers or ''} in "
                f"{executor._describe(pid, window_id)}",
            )

        @tool
        def hotkey(
            pid: int,
            window_id: int,
            keys: list[str],
            foreground: bool = False,
        ) -> str:
            """Press a key combination, e.g. ["ctrl","s"] or ["alt","f4"]."""
            args: dict = {
                "pid": pid,
                "window_id": window_id,
                "keys": keys,
                "delivery_mode": "foreground" if foreground else "background",
            }
            return executor._execute(
                "hotkey",
                args,
                pid=pid,
                window_id=window_id,
                risk="input",
                foreground=foreground,
                detail=f"Hotkey {'+'.join(keys)} in {executor._describe(pid, window_id)}",
            )

        @tool
        def scroll(
            pid: int,
            window_id: int,
            direction: str,
            amount: int = 3,
            by: str = "line",
            element_token: str = "",
            x: int = -1,
            y: int = -1,
            foreground: bool = False,
        ) -> str:
            """Scroll up/down/left/right by a number of line or page ticks."""
            args: dict = {
                "pid": pid,
                "window_id": window_id,
                "direction": direction,
                "amount": amount,
                "by": by,
                "delivery_mode": "foreground" if foreground else "background",
            }
            if element_token:
                args["element_token"] = element_token
            if x >= 0 and y >= 0:
                args["x"], args["y"] = x, y
            return executor._execute(
                "scroll",
                args,
                pid=pid,
                window_id=window_id,
                risk="input",
                foreground=foreground,
                semantic=bool(element_token),
                detail=f"Scroll {direction} {amount} {by} in "
                f"{executor._describe(pid, window_id)}",
            )

        @tool
        def drag(
            pid: int,
            window_id: int,
            from_x: int,
            from_y: int,
            to_x: int,
            to_y: int,
            foreground: bool = False,
        ) -> str:
            """Drag from one window-local point to another (sliders, selections)."""
            args: dict = {
                "pid": pid,
                "window_id": window_id,
                "from_x": from_x,
                "from_y": from_y,
                "to_x": to_x,
                "to_y": to_y,
                "delivery_mode": "foreground" if foreground else "background",
            }
            return executor._execute(
                "drag",
                args,
                pid=pid,
                window_id=window_id,
                risk="input",
                foreground=foreground,
                detail=f"Drag ({from_x},{from_y})→({to_x},{to_y}) in "
                f"{executor._describe(pid, window_id)}",
            )

        @tool
        def launch_app(name: str) -> str:
            """Launch an application by display name (see list_apps). It starts
            in the background and does not take the user's focus. Waits for its
            first window instead of assuming the launch failed."""
            allowed, _decision = executor._authorize(
                f"launch_app — {name}",
                f"Launch application {name!r}",
                risk="launch",
                scope="desktop:launch",
            )
            if not allowed:
                return (
                    "BLOCKED by the user: do not retry this action. Report what "
                    "you were trying to do and stop."
                )
            result = executor._call("launch_app", {"name": name})
            executor._publish(result)
            structured = result.get("structured") or {}
            text = executor._render(result)
            if not result.get("is_error") and (
                "pid" in structured or "windows" in structured
            ):
                pid = int(structured.get("pid") or 0)
                text += executor._wait_for_window(pid, name)
            return text

        @tool
        def bring_to_front(pid: int, window_id: int = 0) -> str:
            """Explicitly raise and focus a window. This moves the user's focus;
            only do it when the task requires it, and it asks for permission."""
            args: dict = {"pid": pid}
            if window_id:
                args["window_id"] = window_id
            return executor._action(
                "bring_to_front",
                args,
                pid=pid,
                window_id=window_id,
                risk="focus",
                foreground=True,
                detail=f"Bring {executor._describe(pid, window_id)} to the front "
                "— this takes the user's focus",
                verify=False,
                mark_focus=True,
            )

        @tool
        def kill_app(pid: int) -> str:
            """Force-terminate a process. Destructive: only when the task says so
            and the user approves."""
            return executor._action(
                "kill_app",
                {"pid": pid},
                pid=pid,
                window_id=0,
                risk="destructive",
                detail=f"Force-terminate pid {pid}",
                verify=False,
            )

        @tool
        def task_complete(summary: str) -> str:
            """Finish the task successfully and report the observed end state."""
            return summary

        @tool
        def needs_clarification(question: str) -> str:
            """Stop and ask the user a question you cannot answer yourself."""
            return question

        return [
            list_apps,
            list_windows,
            set_target,
            get_window_state,
            get_desktop_state,
            verify_state,
            click,
            type_text,
            press_key,
            hotkey,
            scroll,
            drag,
            launch_app,
            bring_to_front,
            kill_app,
            task_complete,
            needs_clarification,
        ]
