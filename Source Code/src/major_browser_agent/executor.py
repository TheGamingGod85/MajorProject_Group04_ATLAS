"""
executor.py — Stateless single-task Browser-Executor.

Extracted from agent.py. The Browser-Executor receives one task string + a live
browser Computer, takes a fresh screenshot as ground truth, then runs the
action loop until the task is complete, fails, or needs clarification.

Each run_task() call starts with a completely fresh message history.
"""

import base64
import threading
import time
from typing import Callable, Literal, Optional, Any

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
    BaseMessage,
    SystemMessage,
)
from langchain_core.tools import tool
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table

from .computers import EnvState, Computer
from . import approval, events

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_RECENT_SCREENSHOTS = 3

# Tools that change the page or the machine. Read-only tools (scroll, hover,
# list_tabs, wait) are not worth a prompt. The gate is the UI's approver.
RISKY_TOOLS = frozenset(
    {
        # Browser risky tools (checked against approval.BROWSER_READ_ONLY in tests)
        "click_at",
        "type_text_at",
        "type_into",
        "click_element",
        "click_ref",
        "select_option",
        "set_checked",
        "seek_media",
        "navigate",
        "key_combination",
        "drag_and_drop",
        "open_new_tab",
        "switch_to_tab",
        "close_tab",
        "go_back",
        "go_forward",
        "search",
    }
)

WINDOWS_RISKY_TOOLS = frozenset(
    {
        "focus_window",
        "open_app",
        "split_screen",
        "swap_split_windows",
        "move_window_side",
        "set_volume",
        "set_brightness",
        "take_screenshot",
        "invoke_menu",
        "vision_access",
    }
)

# Pixel-coordinate tools blocked in tree_first / never modes until vision is unlocked.
PIXEL_TOOLS = frozenset(
    {
        "click_at",
        "hover_at",
        "type_text_at",
        "scroll_at",
        "drag_and_drop",
    }
)

WINDOWS_EXECUTOR_SYSTEM_PROMPT = """\
You are Windows-Automation, a safe desktop automation executor running on Windows. \
You receive ONE self-contained task and execute it using the Windows UI Automation \
(UIA) accessibility tree and safe system tools.

STRICT RULES:
1. USE DIRECT SAFE SYSTEM TOOLS FIRST (NO DESKTOP-ICON HUNTING):
   - If the task asks to launch/open an app, call open_app(app_name=...) IMMEDIATELY on Turn 1 \
     (or list_apps(query=...) if unsure of its exact name). NEVER scroll Program Manager / \
     desktop icons or search Start menus to launch apps.
   - If the task asks for CPU/RAM/battery/processes, audio volume/brightness, split-screen / \
     moving windows, or screenshots, call get_system_usage, get_audio_brightness, set_volume, \
     set_brightness, split_screen, swap_split_windows, move_window_side, or take_screenshot \
     directly on Turn 1 (omit scope or use scope="window" so ATLAS is excluded; use scope="desktop" \
     only when explicitly asked for the full screen).
   - Never attempt to create/delete arbitrary files or run arbitrary shell commands.
2. ACCESSIBILITY TREE FIRST FOR IN-APP INTERACTIONS (NO VISION BY DEFAULT):
   - Screen vision is LOCKED by default. You do NOT have screenshots and must NEVER \
     guess pixel coordinates (click_at, type_text_at, drag_and_drop, scroll_at are blocked).
   - For interacting inside an open app window, inspect its UIA element tree via read_page() / \
     list_windows() ([L0], [L1], ...) and act semantically with click_ref, click_element, \
     type_into, set_checked, select_option, or invoke_menu.
   - To start a new blank tab/document in modern Windows 11 apps (such as Notepad), use \
     key_combination(keys=["control", "n"]) before typing. For single-surface text editors \
     like Notepad, type_into(target="editor", text="...") works directly even if the UIA \
     text control has no label.
   - Only if the UIA tree of the target app is explicitly empty or degraded for a needed control, \
     call request_vision_access(reason="...") to request user permission in ATLAS for \
     screen-vision fallback. Never call request_vision_access before trying read_page().
3. COMPLETION:
   - Call task_complete(summary="...") when the task is fully done with exact observed results.
   - Call needs_clarification(question="...") if blocked or denied.\
"""

EXECUTOR_SYSTEM_PROMPT = """\
You are a Browser-Executor. You receive a single task and a screenshot of the \
current browser state as your ground truth.

You can manage multiple tabs. You can open a new tab, switch tabs, list tabs, \
and close tabs. Keep track of which tab you are in.

Tabs and windows:
- A follow-up that builds on what the open tabs already show belongs in the \
active tab. Stay there.
- A different, unrelated task gets its own tab: call open_new_tab first and \
work there, leaving the existing tabs as they were.
- A tab opened only to look something up temporarily should be closed with \
close_tab once you have the information, returning the user to their tab.
- Only when the task explicitly asks for a new window, call open_new_window. \
It asks the user first because a new window replaces the current one; if they \
decline it opens a tab in the current window instead.

Execute the task using the available tools. Do NOT plan, do NOT converse, \
do NOT ask the user questions mid-task.

Fastest navigation: whenever the task asks to search or play something on a \
known site, navigate() DIRECTLY to the search URL instead of opening the \
homepage and clicking a search bar (e.g. YouTube: \
https://www.youtube.com/results?search_query=..., YouTube Music: \
https://music.youtube.com/search?q=..., Google: \
https://www.google.com/search?q=...).

For typing into form fields, prefer type_into(target=field's placeholder or \
label, text=…) — it finds the field directly and works regardless of window \
size. Use type_text_at only when type_into cannot find the field.

Prefer the DOM over pixels. Call read_page to get the page's text and every \
interactive element — buttons, links, fields, dropdowns, checkboxes, sliders, \
anything with an ARIA role — each with the name a person would use, an L-index \
and its position as @x,y.

Act by name first: click_element, type_into, select_option, set_checked, \
seek_media. When a control has no name to search for — an icon-only button, a \
glyph, the third row's delete — click the L-index read_page gave it. \
Coordinates are the last resort, and read_page's @x,y is where to get them.

Never busy-wait on a screenshot. If an action should have changed the page and \
hasn't, call wait_for_element(target, "visible") — that is what it is for. For \
video, use seek_media(seconds=…) rather than dragging the progress bar.

If an action fails, the error names what to do next. Follow it instead of \
repeating the same call.

When the task is fully done, call task_complete(summary="…") with a concise \
human-readable summary of what you accomplished.

If you genuinely cannot proceed without user input (missing credentials, \
ambiguous target, etc.), call needs_clarification(question="…") with a \
specific question. Do not call this just because a step is hard — try first.\
"""

console = Console()


# ---------------------------------------------------------------------------
# Pydantic argument schemas (reused from agent.py)
# ---------------------------------------------------------------------------


class ClickAtArgs(BaseModel):
    x: int = Field(..., description="The x coordinate (0-1000)")
    y: int = Field(..., description="The y coordinate (0-1000)")


class HoverAtArgs(BaseModel):
    x: int = Field(..., description="The x coordinate (0-1000)")
    y: int = Field(..., description="The y coordinate (0-1000)")


class TypeTextAtArgs(BaseModel):
    x: int = Field(..., description="The x coordinate (0-1000)")
    y: int = Field(..., description="The y coordinate (0-1000)")
    text: str = Field(..., description="The text to type")
    press_enter: bool = Field(False, description="Whether to press enter after typing")
    clear_before_typing: bool = Field(
        True, description="Whether to clear the field before typing"
    )


class TypeIntoArgs(BaseModel):
    target: str = Field(
        ...,
        description="The text field's placeholder, label, or accessible name "
        "(e.g. 'Search', 'Email address')",
    )
    text: str = Field(..., description="The text to type")
    press_enter: bool = Field(False, description="Whether to press enter after typing")
    clear_before_typing: bool = Field(
        True, description="Whether to clear the field before typing"
    )


class ScrollDocumentArgs(BaseModel):
    direction: Literal["up", "down", "left", "right"] = Field(
        ..., description="Direction to scroll"
    )


class ScrollAtArgs(BaseModel):
    x: int = Field(..., description="The x coordinate (0-1000)")
    y: int = Field(..., description="The y coordinate (0-1000)")
    direction: Literal["up", "down", "left", "right"] = Field(
        ..., description="Direction to scroll"
    )
    magnitude: int = Field(800, description="Scroll magnitude in pixels")


class NavigateArgs(BaseModel):
    url: str = Field(..., description="The URL to navigate to")


class KeyCombinationArgs(BaseModel):
    keys: str = Field(..., description="Key combination, e.g. 'control+c'")


class DragAndDropArgs(BaseModel):
    x: int = Field(..., description="Start x coordinate (0-1000)")
    y: int = Field(..., description="Start y coordinate (0-1000)")
    destination_x: int = Field(..., description="End x coordinate (0-1000)")
    destination_y: int = Field(..., description="End y coordinate (0-1000)")


class TaskCompleteArgs(BaseModel):
    summary: str = Field(
        ..., description="Human-readable summary of what was accomplished"
    )


class NeedsClarificationArgs(BaseModel):
    question: str = Field(
        ..., description="The specific question to surface to the user"
    )


class OpenNewTabArgs(BaseModel):
    url: str = Field("", description="Optional URL to navigate to in the new tab")


class OpenNewWindowArgs(BaseModel):
    url: str = Field("", description="Optional URL to load in the new window")


class SwitchToTabArgs(BaseModel):
    index: int = Field(..., description="0-based index of the tab to switch to")


class CloseTabArgs(BaseModel):
    index: int = Field(..., description="0-based index of the tab to close")


class TargetArgs(BaseModel):
    target: str = Field(
        ...,
        description="The element's visible text or accessible name, "
        "e.g. 'Sign in', 'Search', 'Remember me'",
    )


class ReadPageArgs(BaseModel):
    max_chars: int = Field(
        4000, description="Maximum characters to return (raise for long pages)"
    )


class SelectOptionArgs(TargetArgs):
    value: str = Field(
        ..., description="The option to choose — its value or its visible text"
    )


class SetCheckedArgs(TargetArgs):
    checked: bool = Field(True, description="True to tick, False to clear")


class ClickElementArgs(TargetArgs):
    fraction: Optional[float] = Field(
        None,
        description="Aim at this point along the element instead of its centre, "
        "0.0–1.0. Use it for sliders and progress bars, e.g. 0.2 for 20%.",
    )


class ClickRefArgs(BaseModel):
    ref: str = Field(
        ...,
        description="The L-index read_page printed, e.g. 'L7'",
    )


class WaitForElementArgs(TargetArgs):
    state: Literal["attached", "detached", "visible", "hidden"] = Field(
        "visible", description="What to wait for: it appearing, or going away"
    )
    timeout_ms: int = Field(10000, description="Give up after this many milliseconds")


class SeekMediaArgs(BaseModel):
    seconds: float = Field(..., description="Absolute time to jump to, in seconds")
    media_index: int = Field(
        0, description="Which video/audio on the page, if there is more than one"
    )


class RequestVisionAccessArgs(BaseModel):
    reason: str = Field(
        ...,
        description="Specific reason why UIA accessibility tree is insufficient and screen vision is required",
    )


# ---------------------------------------------------------------------------
# Browser-Executor
# ---------------------------------------------------------------------------


class Executor:
    """
    Stateless Executor (Browser-Executor or Windows-Automation).

    Each call to run_task() starts fresh — no conversation history is carried
    over between calls. The Executor is meant to be long-lived (one per
    session), while run_task() is called once per Planner request.
    """

    # Actions that read state without changing it — no verification budget spent.
    _READ_ONLY_TOOLS = {
        "read_page",
        "list_tabs",
        "wait_5_seconds",
        "wait_for_element",
        "get_dropdown_options",
    }

    def __init__(
        self,
        computer: Computer,
        model: BaseChatModel,
        *,
        vision_mode: Optional[Literal["always", "tree_first", "never"]] = None,
        executor_name: Optional[str] = None,
        system_prompt: Optional[str] = None,
        vision_permission_provider: Optional[Callable[[], str]] = None,
    ):
        self._computer = computer
        self._model = model
        self._vision_mode: Literal["always", "tree_first", "never"] = (
            vision_mode or getattr(computer, "default_vision_mode", "always")
        )
        self._supports_browser_tabs: bool = bool(
            getattr(computer, "supports_browser_tabs", True)
        )
        self._executor_name: str = executor_name or (
            "Browser-Executor"
            if self._supports_browser_tabs
            else "Windows-Automation"
        )
        self._system_prompt: str = system_prompt or (
            EXECUTOR_SYSTEM_PROMPT
            if self._supports_browser_tabs
            else WINDOWS_EXECUTOR_SYSTEM_PROMPT
        )
        self._vision_permission_provider = vision_permission_provider
        self._vision_unlocked: bool = self._vision_mode == "always"
        self._last_state: Optional[EnvState] = None
        self._last_task = ""
        self._tools = self._build_tools()
        self._model_with_tools = self._model.bind_tools(self._tools)
        self._stop = threading.Event()
        self._grants: set[tuple[str, str]] = set()

    def request_stop(self) -> None:
        """Ask the in-flight run_task() to bail out at the next step boundary."""
        self._stop.set()

    def clear_stop(self) -> None:
        """Forget a previous stop so the next run_task() executes normally."""
        self._stop.clear()

    def clear_grants(self) -> None:
        """Drop chat-scoped approvals (a chat change must not inherit them)."""
        self._grants.clear()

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
        if events.get_approver() is not None:
            return "once" if events.require_approval(action, detail) else "block"
        return approval.ask_console(action, detail, risk=risk, explanation=explanation)

    def _authorize(
        self, action: str, detail: str, *, risk: str, scope: str, explanation: str = ""
    ) -> tuple[bool, str]:
        """Allow if a chat grant covers this exact scope+risk, else ask."""
        if (scope, risk) in self._grants:
            return True, "chat"
        decision = self.request_decision(
            action, detail, risk=risk, scope=scope, explanation=explanation
        )
        if decision == "chat" and not approval.ungrantable(risk):
            self._grants.add((scope, risk))
        return decision in ("once", "chat"), decision

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_task(self, task: str, max_iterations: int = 10) -> dict:
        """
        Execute a single self-contained task.

        Returns a structured result dict:
        {
            "status":                "success" | "failed" | "needs_clarification" | "stopped",
            "summary":               str,
            "milestones":            list[str],
            "final_url":             str,
            "tabs":                  list[dict],  # list of open tabs
            "clarification_question": str | None,
        }
        """
        milestones: list[str] = []
        # One entry per mutating action, used by BrowserVerifier after the run.
        checks: list[dict] = []
        self._vision_unlocked = self._vision_mode == "always"
        self._last_state = None

        # Built before recording this task so it describes the state the task
        # starts from, not itself.
        tab_context = self._tab_context()
        self._last_task = task

        try:
            return self._run_task_loop(
                task, max_iterations, milestones, checks, tab_context
            )
        finally:
            self._vision_unlocked = self._vision_mode == "always"
            self._last_state = None

    def _run_task_loop(
        self,
        task: str,
        max_iterations: int,
        milestones: list[str],
        checks: list[dict],
        tab_context: str,
    ) -> dict:
        # --- Ground-truth state before any action ---
        if self._vision_mode == "always":
            initial_state = self._computer.current_state()
            screenshot_b64 = base64.b64encode(initial_state.screenshot).decode("utf-8")
            self._publish_view(initial_state, screenshot_b64)
            initial_human = HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": f"Task: {task}\n\n{tab_context}\n\nHere is the current browser state:",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{screenshot_b64}"},
                    },
                ]
            )
        else:
            # Tree-first / no-vision mode: NEVER capture or send pixels on start.
            env_ctx = ""
            if callable(getattr(self._computer, "task_context", None)):
                try:
                    env_ctx = self._computer.task_context(task) or ""
                except Exception:
                    env_ctx = ""
            try:
                tree_state = self._computer.read_page(max_chars=4000)
            except Exception as exc:
                tree_state = f"Accessibility tree read error: {exc}"
            ctx_prefix = f"{env_ctx}\n\n" if env_ctx else ""
            initial_human = HumanMessage(
                content=(
                    f"Task: {task}\n\n"
                    f"{ctx_prefix}"
                    "Here is the current accessibility state (screen vision is LOCKED; "
                    "use UIA tree tools or safe system controls — do NOT guess pixel coordinates):\n\n"
                    f"{tree_state}"
                )
            )

        events.status("running", f"Task: {task}")

        messages: list[BaseMessage] = [
            SystemMessage(content=self._system_prompt),
            initial_human,
        ]

        tool_map = {t.name: t for t in self._tools}

        for iteration in range(max_iterations):
            if self._stop.is_set():
                return self._stopped_result(milestones, checks)
            with console.status(f"{self._executor_name}: thinking…", spinner="dots"):
                response = self._model_with_tools.invoke(messages)
            if self._stop.is_set():
                return self._stopped_result(milestones, checks)
            messages.append(response)

            if not response.tool_calls:
                # Model gave a plain text response without completing — treat as failure
                events.status("failed", "Stopped without completing the task.")
                return {
                    "status": "failed",
                    "summary": response.content
                    or f"{self._executor_name} stopped without completing the task.",
                    "milestones": milestones,
                    "final_url": self._computer.current_state().url,
                    "tabs": self._computer.get_tabs(),
                    "clarification_question": None,
                    "verification": self._verification(checks),
                }

            # --- Process each tool call ---
            early_return: Optional[dict] = None

            for tc in response.tool_calls:
                name = tc["name"]
                args = tc["args"]

                # Log tool call
                arg_str = ", ".join(f"{k}={v}" for k, v in args.items())
                table = Table(expand=True, show_header=True, header_style="bold")
                table.add_column(self._executor_name, style="dim", ratio=1)
                table.add_column("Tool", style="cyan", ratio=1)
                table.add_row(
                    response.content or "",
                    f"{name}({arg_str})",
                )
                console.print(table)
                if response.content:
                    events.activity(f"{self._executor_name}: {response.content}")
                events.activity(f"{self._executor_name} → {name}({arg_str})")
                events.status("step", f"{name}({arg_str})")

                # --- Hardcore vision lock: block pixel tools until vision is unlocked ---
                if name in PIXEL_TOOLS and not self._vision_unlocked:
                    events.status("denied", f"{name} blocked (vision locked)")
                    messages.append(
                        ToolMessage(
                            content=(
                                f"BLOCKED: '{name}' requires screen vision, which is LOCKED in tree-first mode. "
                                "Use UIA accessibility tree tools (read_page, click_ref, click_element, type_into, "
                                "invoke_menu) or safe system tools first. Only if the UIA tree is empty or degraded, "
                                "call request_vision_access(reason='...') to ask user permission."
                            ),
                            tool_call_id=tc["id"],
                        )
                    )
                    continue

                # --- Safety gate: ask before anything that changes the page/system ---
                if self._supports_browser_tabs:
                    gate = approval.classify("browser", name, args)
                    needs_gate = gate.required and name not in (
                        "open_new_window",
                        "request_vision_access",
                    )
                elif name in RISKY_TOOLS or name in WINDOWS_RISKY_TOOLS:
                    gate = approval.classify("windows_automation", name, args)
                    needs_gate = name != "request_vision_access"
                else:
                    gate = None
                    needs_gate = False

                if needs_gate and gate is not None:
                    allowed, decision = self._authorize(
                        gate.action,
                        gate.detail,
                        risk=gate.risk,
                        scope=gate.scope,
                        explanation=gate.explanation,
                    )
                    events.activity(
                        f"approval · {gate.risk} · {decision} · {gate.scope}"
                    )
                    if not allowed:
                        events.status("denied", f"{name} was denied by the user")
                        messages.append(
                            ToolMessage(
                                content=(
                                    "The user DENIED this action. Do not retry it. "
                                    "Choose a different approach or stop and report."
                                ),
                                tool_call_id=tc["id"],
                            )
                        )
                        continue

                # --- Special completion tools ---
                if name == "task_complete":
                    summary = args.get("summary", "Task completed.")
                    milestones.append("task_complete")
                    events.status("completed", summary)
                    messages.append(ToolMessage(content=summary, tool_call_id=tc["id"]))
                    early_return = {
                        "status": "success",
                        "summary": summary,
                        "milestones": milestones,
                        "final_url": self._computer.current_state().url,
                        "tabs": self._computer.get_tabs(),
                        "clarification_question": None,
                        "verification": self._verification(checks),
                    }

                elif name == "needs_clarification":
                    question = args.get(
                        "question", f"{self._executor_name} needs more information."
                    )
                    events.status("needs_input", question)
                    messages.append(
                        ToolMessage(content=question, tool_call_id=tc["id"])
                    )
                    early_return = {
                        "status": "needs_clarification",
                        "summary": "Task paused — needs user input.",
                        "milestones": milestones,
                        "final_url": self._computer.current_state().url,
                        "tabs": self._computer.get_tabs(),
                        "clarification_question": question,
                        "verification": self._verification(checks),
                    }

                elif name in tool_map:
                    # F04: one failing action must not kill the whole run — feed the
                    # error back plus a fresh screenshot (only if vision unlocked) so the model can recover.
                    tracked = (
                        self._supports_browser_tabs
                        and name not in self._READ_ONLY_TOOLS
                    )
                    before = self._fingerprint() if tracked else None
                    error = None
                    try:
                        result_text = tool_map[name].invoke(args)
                        if (
                            self._supports_browser_tabs
                            and self._vision_mode != "always"
                            and not self._vision_unlocked
                            and name
                            in (
                                "navigate",
                                "go_back",
                                "go_forward",
                                "search",
                                "open_new_tab",
                                "switch_to_tab",
                                "close_tab",
                                "click_element",
                                "click_ref",
                                "type_into",
                                "select_option",
                                "set_checked",
                                "wait_for_element",
                            )
                        ):
                            try:
                                dom_snap = self._computer.read_page(max_chars=3000)
                                result_text = f"{result_text}\n\n[Updated DOM]\n{dom_snap}"
                            except Exception:
                                pass
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        result_text = (
                            f"Action '{name}' failed ({error}). "
                            "The page may be unchanged — check the screenshot, then "
                            "retry the action or use a different approach."
                        )
                        if self._vision_unlocked:
                            try:
                                self._last_state = self._computer.current_state(
                                    allow_capture=True
                                )
                            except TypeError:
                                try:
                                    self._last_state = self._computer.current_state()
                                except Exception:
                                    self._last_state = None
                            except Exception:
                                self._last_state = None
                    if tracked:
                        checks.append(self._browser_check(name, before, error))
                    messages.append(
                        ToolMessage(content=result_text, tool_call_id=tc["id"])
                    )

                    # Track milestones for navigation / interaction
                    if name == "navigate":
                        milestones.append(f"navigated to {args.get('url', '')}")
                    elif name in (
                        "open_app",
                        "split_screen",
                        "swap_split_windows",
                        "move_window_side",
                        "set_volume",
                        "set_brightness",
                        "take_screenshot",
                        "request_vision_access",
                    ):
                        milestones.append(f"{name}")
                    elif (
                        name in ("click_at", "type_text_at", "type_into", "click_ref", "click_element")
                        and len(milestones) == 0
                    ):
                        milestones.append("started interaction")

                    # Append screenshot ONLY when vision is active/unlocked and non-empty
                    if (
                        self._last_state
                        and getattr(self._last_state, "screenshot", b"")
                        and (self._vision_mode == "always" or self._vision_unlocked)
                    ):
                        ss_b64 = base64.b64encode(self._last_state.screenshot).decode(
                            "utf-8"
                        )
                        self._publish_view(self._last_state, ss_b64)
                        messages.append(
                            HumanMessage(
                                content=[
                                    {
                                        "type": "text",
                                        "text": f"Screenshot after {name}:",
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:image/png;base64,{ss_b64}"
                                        },
                                    },
                                ]
                            )
                        )
                    self._last_state = None

                else:
                    messages.append(
                        ToolMessage(
                            content=f"Error: unknown tool '{name}'.",
                            tool_call_id=tc["id"],
                        )
                    )

            if early_return is not None:
                return early_return

            self._prune_old_screenshots(messages)
            time.sleep(0.5)

        # Max iterations hit
        final_url = self._computer.current_state().url
        events.status("failed", f"Reached max iterations ({max_iterations}).")
        return {
            "status": "failed",
            "summary": f"Reached max iterations ({max_iterations}) without completing the task.",
            "milestones": milestones,
            "final_url": final_url,
            "tabs": self._computer.get_tabs(),
            "clarification_question": None,
            "verification": self._verification(checks),
        }

    def _stopped_result(
        self, milestones: list[str], checks: list[dict] | None = None
    ) -> dict:
        events.status("stopped", "Stopped by the user.")
        try:
            final_url = self._computer.current_state().url
            tabs = self._computer.get_tabs()
        except Exception:
            final_url, tabs = "", []  # browser may be gone already
        return {
            "status": "stopped",
            "summary": "Stopped by the user.",
            "milestones": milestones,
            "final_url": final_url,
            "tabs": tabs,
            "clarification_question": None,
            "verification": self._verification(checks or []),
        }

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Verification evidence
    # ------------------------------------------------------------------

    def _fingerprint(self) -> Optional[dict]:
        try:
            fingerprint = self._computer.page_fingerprint()
            return fingerprint if isinstance(fingerprint, dict) else None
        except Exception:
            return None

    def _browser_check(
        self, name: str, before: Optional[dict], error: Optional[str]
    ) -> dict:
        after = self._fingerprint()
        if error:
            status, detail = "failed", error
        elif before is None or after is None:
            status, detail = "inconclusive", "page fingerprint unavailable"
        elif after != before:
            status, detail = "verified", "page state changed"
        else:
            # A click can legitimately change nothing visible (focus, no-op),
            # so no change is not proof the action failed.
            status, detail = "inconclusive", "page state did not change"
        return {"action": name, "kind": "browser", "status": status, "detail": detail}

    @staticmethod
    def _verification(checks: list[dict]) -> dict:
        return {"kind": "browser", "checks": checks}

    def _publish_view(self, state: EnvState, b64: str) -> None:
        """Hand one frame to the UI's live view pane. Never raises.

        ponytail: full-resolution PNG per action. Downscale or stream as JPEG
        if a big page makes the stdio pipe the bottleneck.
        """
        try:
            events.view(b64, state.url)
        except Exception:
            pass

    def _denormalize_x(self, x: int) -> int:
        return int(x / 1000 * self._computer.screen_size()[0])

    def _denormalize_y(self, y: int) -> int:
        return int(y / 1000 * self._computer.screen_size()[1])

    def _tab_context(self) -> str:
        """What the model needs to decide stay-vs-new-tab for this task."""
        try:
            tabs = self._computer.get_tabs()
        except Exception:
            tabs = []
        if not tabs:
            return "No tabs are open yet — the first action opens the browser."
        lines = ["Open tabs:"]
        for tab in tabs:
            active = " (ACTIVE)" if tab.get("is_active") else ""
            lines.append(f"  [{tab.get('index')}] {tab.get('url', '')}{active}")
        if self._last_task:
            lines.append(f"Previous browser task: {self._last_task}")
        else:
            lines.append("This is the first browser task: work in the ACTIVE tab.")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Tool construction
    # ------------------------------------------------------------------

    def _build_tools(self) -> list:
        """Build and return all browser tools + completion sentinels."""

        # Capture self for use inside closures
        executor = self

        @tool
        def open_web_browser() -> str:
            """Opens the web browser and returns the current state."""
            state = executor._computer.open_web_browser()
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool(args_schema=ClickAtArgs)
        def click_at(x: int, y: int) -> str:
            """Clicks at a specific x, y coordinate (0-1000 scale)."""
            state = executor._computer.click_at(
                x=executor._denormalize_x(int(x)),
                y=executor._denormalize_y(int(y)),
            )
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool(args_schema=HoverAtArgs)
        def hover_at(x: int, y: int) -> str:
            """Hovers at a specific x, y coordinate (0-1000 scale)."""
            state = executor._computer.hover_at(
                x=executor._denormalize_x(int(x)),
                y=executor._denormalize_y(int(y)),
            )
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool(args_schema=TypeTextAtArgs)
        def type_text_at(
            x: int,
            y: int,
            text: str,
            press_enter: bool = False,
            clear_before_typing: bool = True,
        ) -> str:
            """Types text at a specific x, y coordinate (0-1000 scale)."""
            if isinstance(press_enter, str):
                press_enter = press_enter.lower() == "true"
            if isinstance(clear_before_typing, str):
                clear_before_typing = clear_before_typing.lower() == "true"
            state = executor._computer.type_text_at(
                x=executor._denormalize_x(int(x)),
                y=executor._denormalize_y(int(y)),
                text=text,
                press_enter=press_enter,
                clear_before_typing=clear_before_typing,
            )
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool(args_schema=TypeIntoArgs)
        def type_into(
            target: str,
            text: str,
            press_enter: bool = False,
            clear_before_typing: bool = True,
        ) -> str:
            """Types into a text field located by its placeholder/label/name. \
Prefer this over type_text_at for form fields — it survives window resizes."""
            state = executor._computer.type_into(
                target=target,
                text=text,
                press_enter=press_enter,
                clear_before_typing=clear_before_typing,
            )
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool(args_schema=ScrollDocumentArgs)
        def scroll_document(direction: Literal["up", "down", "left", "right"]) -> str:
            """Scrolls the entire webpage in a direction."""
            state = executor._computer.scroll_document(direction)
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool(args_schema=ScrollAtArgs)
        def scroll_at(
            x: int,
            y: int,
            direction: Literal["up", "down", "left", "right"],
            magnitude: int = 800,
        ) -> str:
            """Scrolls at a specific x, y coordinate (0-1000 scale)."""
            state = executor._computer.scroll_at(
                x=executor._denormalize_x(int(x)),
                y=executor._denormalize_y(int(y)),
                direction=direction,
                magnitude=int(magnitude),
            )
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool
        def wait_5_seconds() -> str:
            """Waits for 5 seconds (useful for page loads or animations)."""
            state = executor._computer.wait_5_seconds()
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool
        def go_back() -> str:
            """Navigates back in browser history."""
            state = executor._computer.go_back()
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool
        def go_forward() -> str:
            """Navigates forward in browser history."""
            state = executor._computer.go_forward()
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool
        def search() -> str:
            """Jumps to the configured search engine."""
            state = executor._computer.search()
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool(args_schema=NavigateArgs)
        def navigate(url: str) -> str:
            """Navigates directly to a URL."""
            state = executor._computer.navigate(url)
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool(args_schema=KeyCombinationArgs)
        def key_combination(keys: str) -> str:
            """Presses a key combination, e.g. 'control+c'. Use '+' to separate keys."""
            state = executor._computer.key_combination(keys.split("+"))
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool(args_schema=DragAndDropArgs)
        def drag_and_drop(
            x: int, y: int, destination_x: int, destination_y: int
        ) -> str:
            """Drags from (x, y) to (destination_x, destination_y). All coords 0-1000."""
            state = executor._computer.drag_and_drop(
                x=executor._denormalize_x(int(x)),
                y=executor._denormalize_y(int(y)),
                destination_x=executor._denormalize_x(int(destination_x)),
                destination_y=executor._denormalize_y(int(destination_y)),
            )
            executor._last_state = state
            return f"Current URL: {state.url}"

        @tool(args_schema=TaskCompleteArgs)
        def task_complete(summary: str) -> str:
            """Call this when the task is fully done. Provide a human-readable summary."""
            return f"TASK_COMPLETE: {summary}"

        @tool(args_schema=NeedsClarificationArgs)
        def needs_clarification(question: str) -> str:
            """Call this if you cannot proceed without user input. State the specific question."""
            return f"NEEDS_CLARIFICATION: {question}"

        @tool(args_schema=ReadPageArgs)
        def read_page(max_chars: int = 4000) -> str:
            """Reads the page's text and interactive elements straight from the \
            DOM. Cheaper and more reliable than reading the screenshot — call it \
            to learn what is on the page and what things are called."""
            try:
                return executor._computer.read_page(max_chars=int(max_chars))
            except NotImplementedError as exc:
                return f"This environment has no DOM access ({exc})."
            except Exception as exc:
                return f"read_page failed ({type(exc).__name__}: {exc})."

        @tool(args_schema=ClickElementArgs)
        def click_element(target: str, fraction: Optional[float] = None) -> str:
            """Clicks the button, link or tab with this visible text or \
            accessible name. Prefer over click_at — no coordinates needed. \
            Pass fraction (0.0-1.0) to aim along a slider or progress bar."""
            state = executor._computer.click_element(target=target, fraction=fraction)
            executor._last_state = state
            return f"Clicked {target!r}. Current URL: {state.url}"

        @tool(args_schema=SelectOptionArgs)
        def select_option(target: str, value: str) -> str:
            """Chooses an option in the dropdown with this label (its value or \
            its visible text). read_page lists every dropdown and its options."""
            state = executor._computer.select_option(target=target, value=value)
            executor._last_state = state
            return f"Selected {value!r} in {target!r}. Current URL: {state.url}"

        @tool(args_schema=SetCheckedArgs)
        def set_checked(target: str, checked: bool = True) -> str:
            """Ticks or clears the checkbox / radio button with this label."""
            if isinstance(checked, str):
                checked = checked.lower() == "true"
            state = executor._computer.set_checked(target=target, checked=bool(checked))
            executor._last_state = state
            return f"{'Ticked' if checked else 'Cleared'} {target!r}. Current URL: {state.url}"

        @tool(args_schema=ClickRefArgs)
        def click_ref(ref: str) -> str:
            """Clicks the control by the L-index read_page printed, e.g. 'L7'. \
            Use only when the control has no name to search for — an icon-only \
            button, a glyph, a repeated row action. Prefer click_element, which \
            survives the page changing."""
            state = executor._computer.click_ref(ref=ref)
            executor._last_state = state
            return f"Clicked {ref}. Current URL: {state.url}"

        @tool(args_schema=SeekMediaArgs)
        def seek_media(seconds: float, media_index: int = 0) -> str:
            """Jumps a video or audio to an absolute time in seconds — exact, \
            unlike dragging the progress bar. read_page reports each media \
            element's duration, so convert minutes to seconds first."""
            state = executor._computer.seek_media(
                seconds=float(seconds), media_index=int(media_index)
            )
            executor._last_state = state
            return f"Jumped to {seconds}s. Current URL: {state.url}"

        @tool(args_schema=WaitForElementArgs)
        def wait_for_element(
            target: str,
            state: Literal["attached", "detached", "visible", "hidden"] = "visible",
            timeout_ms: int = 10000,
        ) -> str:
            """Waits for an element to appear or disappear. Use this instead of \
            re-taking screenshots when a page is still loading — e.g. wait for \
            'Results' after submitting a search, or 'Loading' to go away."""
            result = executor._computer.wait_for_element(
                target=target, state=state, timeout_ms=int(timeout_ms)
            )
            executor._last_state = result
            return f"{target!r} is {state}. Current URL: {result.url}"

        # --- Tab Management Tools ---
        @tool(args_schema=OpenNewTabArgs)
        def open_new_tab(url: str = "") -> str:
            """Opens a new browser tab. Make sure to specify a URL to navigate to."""
            try:
                state = executor._computer.open_new_tab(url)
                executor._last_state = state
                tabs = executor._computer.get_tabs()
                index = next(
                    (t["index"] for t in tabs if t.get("is_active")), None
                )
                return (
                    f"New tab [{index}] opened. Current URL: {state.url}. "
                    "Close it with close_tab when you are done with it."
                )
            except Exception as e:
                return f"Failed to open new tab: {e}"

        @tool(args_schema=SwitchToTabArgs)
        def switch_to_tab(index: int) -> str:
            """Switches focus to the tab at the given 0-based index."""
            try:
                state = executor._computer.switch_to_tab(int(index))
                executor._last_state = state
                return f"Switched to tab {index}. Current URL: {state.url}"
            except Exception as e:
                return f"Failed to switch tab: {e}"

        @tool(args_schema=CloseTabArgs)
        def close_tab(index: int) -> str:
            """Closes the tab at the given 0-based index."""
            try:
                state = executor._computer.close_tab(int(index))
                executor._last_state = state
                return f"Closed tab {index}. Current URL is now: {state.url}"
            except Exception as e:
                return f"Failed to close tab: {e}"

        @tool(args_schema=OpenNewWindowArgs)
        def open_new_window(url: str = "") -> str:
            """Replaces the browser window with a fresh one. Only use when the \
            task explicitly asks for a new window. Asks the user first, because \
            the current window and its tabs close. If they decline, a tab in the \
            current window is opened instead."""
            if not executor._authorize(
                "open_new_window",
                "Opening a new browser window closes the current window and all "
                "of its tabs. Continue?",
                risk=approval.DESTRUCTIVE,
                scope=f"browser:open_new_window:{url}",
                explanation=approval.EXPLANATIONS[approval.DESTRUCTIVE],
            )[0]:
                state = executor._computer.open_new_tab(url)
                executor._last_state = state
                return (
                    "The user declined the new window, so a tab was opened in the "
                    f"current window instead. Current URL: {state.url}"
                )
            state = executor._computer.open_new_window(url)
            executor._last_state = state
            return f"New browser window opened. Current URL: {state.url}"

        @tool
        def list_tabs() -> str:
            """Returns a list of all currently open tabs with their indices and URLs."""
            try:
                tabs = executor._computer.get_tabs()
                if not tabs:
                    return "No tabs found (or environment doesn't support multi-tab)."

                lines = ["Open Tabs:"]
                for t in tabs:
                    active_str = " (ACTIVE)" if t["is_active"] else ""
                    lines.append(
                        f"  [{t['index']}] {t['title']} | {t['url']}{active_str}"
                    )
                return "\n".join(lines)
            except Exception as e:
                return f"Failed to list tabs: {e}"

        @tool(args_schema=RequestVisionAccessArgs)
        def request_vision_access(reason: str) -> str:
            """Request user permission in ATLAS to capture screen vision as a fallback \
            when the UIA accessibility tree is empty, degraded, or lacks the control."""
            perm = (
                executor._vision_permission_provider()
                if executor._vision_permission_provider is not None
                else "ask"
            )
            perm = str(perm or "ask").strip().lower()
            if perm == "never" or executor._vision_mode == "never":
                return (
                    "Screen vision is disabled by user settings ('never'). "
                    "Continue using the UIA accessibility tree or call needs_clarification."
                )
            if perm == "ask":
                approved = events.require_approval(
                    "vision_access",
                    f"Windows Automation requests screen vision fallback: {reason}",
                )
                if not approved:
                    return (
                        "The user DENIED screen vision access. Do not retry requesting vision; "
                        "continue with the UIA tree or call needs_clarification."
                    )

            executor._vision_unlocked = True
            try:
                state = executor._computer.current_state(allow_capture=True)
            except TypeError:
                state = executor._computer.current_state()
            executor._last_state = state
            return (
                "Screen vision unlocked for this task. Screenshot attached; "
                "coordinate tools (click_at, type_text_at, drag_and_drop) are now enabled "
                "if UIA cannot reach the target."
            )

        common_tools = [
            click_at,
            hover_at,
            type_text_at,
            type_into,
            read_page,
            click_element,
            click_ref,
            select_option,
            set_checked,
            scroll_document,
            scroll_at,
            wait_5_seconds,
            key_combination,
            drag_and_drop,
            task_complete,
            needs_clarification,
        ]

        if not self._supports_browser_tabs:
            tools = list(common_tools)
            if self._vision_mode != "always":
                tools.append(request_vision_access)
            extra_fn = getattr(self._computer, "extra_tools", None)
            if callable(extra_fn):
                tools.extend(extra_fn(self))
            return tools

        browser_tools = [
            open_web_browser,
            *common_tools,
            wait_for_element,
            seek_media,
            go_back,
            go_forward,
            search,
            navigate,
            open_new_tab,
            open_new_window,
            switch_to_tab,
            close_tab,
            list_tabs,
        ]
        if self._vision_mode != "always":
            browser_tools.append(request_vision_access)
        return browser_tools

    # ------------------------------------------------------------------
    # History management
    # ------------------------------------------------------------------

    def _prune_old_screenshots(self, messages: list[BaseMessage]) -> None:
        """Remove images from older messages to keep the context window lean."""
        count = 0
        for msg in reversed(messages):
            if isinstance(msg, (HumanMessage, ToolMessage)) and isinstance(
                msg.content, list
            ):
                has_img = any(
                    isinstance(item, dict) and item.get("type") == "image_url"
                    for item in msg.content
                )
                if has_img:
                    count += 1
                    if count > MAX_RECENT_SCREENSHOTS:
                        msg.content = [
                            item
                            for item in msg.content
                            if not (
                                isinstance(item, dict)
                                and item.get("type") == "image_url"
                            )
                        ]
