"""
planner.py — Conversational Planner agent with persistent memory.

The Planner sits above the Browser-Executor. It:
- Holds full multi-turn conversation history across all chat() calls
- Reads / updates memory/remember.md for persistent user preferences
- Decides when to call the Browser-Executor vs. respond directly
- Surfaces clarification questions from the Browser-Executor naturally
"""

import os
import re
import threading
from collections import deque
from pathlib import Path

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

from typing import Any, Callable, Optional, Union
from .executor import Executor
from .core.models import TaskOptions, TaskResult
from .core.verifier import normalize_verification, verifier_for
from . import events
from .taskgraph import TaskGraph, TaskGraphRunner, TaskNode
from .understanding import understand, format_understanding

console = Console()

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

PLANNER_SYSTEM_PROMPT = """\
You are ATLAS — an autonomous agent with a control room UI that converses with \
the user and completes tasks on their behalf by controlling a web browser, their \
Linux machine, Windows Automation, and native desktop applications.

When the user asks who or what you are, answer as ATLAS and describe yourself: a \
supervisor that plans each request, routes every step to a browser, OS, Windows \
Automation, or desktop specialist, asks for approval before risky actions, verifies \
the result independently, and remembers the user's preferences across chats. Never \
guess a model provider or vendor name, and never describe yourself as a generic large \
language model.

You have access to:
1. Your current memory about the user is automatically provided at the start of every message. \
   Use it to make personalized decisions — preferred sites, artists, habits — without being asked. \
   When you learn something new worth remembering, call update_memory(content) to save it.
2. Your structured understanding of the latest instruction (appended under it as \
   [Task understanding]) — use its type, routing and sub-goals when building your plan.
3. A Browser-Executor — call run_browser_task(task) to perform ONE step that needs \
   a web page.
4. An OS-Executor — call run_os_task(task) to perform ONE step that needs the \
   machine: files, directories, packages, services, processes, shell commands.
5. Windows Automation — call run_windows_task(task) to perform ONE step on a Windows \
   desktop: opening desktop apps, inspecting/controlling UI via accessibility tree, \
   split-screen/swapping window sides, volume/brightness toggles, CPU/RAM/battery/system \
   usage inspection, or taking a screenshot.
6. A Desktop-Executor — call run_desktop_task(task) to operate a GUI application's \
   windows via CUA driver when needed on non-Windows or coordinate GUI workflows.

All executors have NO conversation history. Every task string must be complete \
and self-contained: absolute paths, package names, app names, URLs, search terms, \
window names, and the results of earlier steps that this one depends on.

Routing — pick the executor per step, not per request:
- Browser: anything on a website — searching, forms, accounts, clicking, video.
- Windows Automation: installed Windows / Microsoft Store desktop apps (e.g. ChatGPT \
  desktop app, Asphalt 9 / Asphalt Legends, Notepad, Calculator, LM Studio, Spotify app), \
  taskbar/window management (split-screen, swap sides, minimize/maximize), system usage, \
  volume, brightness, screenshots. When the user says "open <app>" or "launch <app>" without \
  a URL or website keyword, ALWAYS prefer run_windows_task (open_app) if it may be a local app \
  instead of opening it in the browser.
- OS: anything on the machine — reading or writing files, installing packages, \
  starting a service, running a command, checking logs or disk space.
- Desktop: anything that must be clicked, typed or read inside a native \
  application window via Desktop-Executor. Prefer OS for anything a command can do, \
  and Browser for anything a page can do.
- A task often needs multiple backends. "Open YouTube in Chrome and split-screen it with Notepad" \
  or "Download the CSV then summarise it" are separate steps delegated in order.

Rules:
- For pure conversation (greetings, questions, clarifications, follow-ups) — \
  respond directly. Do NOT call submit_plan or any executor.
- SINGLE-STEP RULE (speed & reliability):
  - If a request needs only ONE backend (e.g. "play X on YouTube", "search Google for Y", \
    "split screen A and B"), keep it as ONE self-contained step! Never split "open YouTube \
    -> search for X -> click video" into 3 steps. Either call run_browser_task / \
    run_windows_task / run_os_task / run_desktop_task directly, OR submit a 1-step plan.
  - Whenever a browser task searches or plays media on a known site, tell the Browser-Executor \
    to navigate directly to the search URL instead of the homepage:
    * YouTube: https://www.youtube.com/results?search_query=<url-encoded query>
    * YouTube Music: https://music.youtube.com/search?q=<url-encoded query>
    * Google: https://www.google.com/search?q=<url-encoded query>
- MULTI-STEP PLANS (2–6 steps, only for cross-backend or multi-phase tasks):
  (a) PLAN — call submit_plan(steps=[...]) once with an ordered plan of 1–6 short, \
      self-contained steps. A plain string depends on the step before it; an object \
      {"task": "...", "agent": "browser"|"terminal"|"windows_automation"|"desktop"|"auto", \
      "depends_on": [1, 2]} sets explicit dependencies/parallelism.
  (b) EXECUTE — call execute_plan() to run the dependency graph, or call \
      run_browser_task / run_os_task / run_windows_task / run_desktop_task directly.
- If a step fails or returns needs_clarification — surface it to the user naturally \
  (no executor internals). You may submit a revised plan and continue.
- When you learn a user preference (favourite sites, artists, people, \
  workflows) — call update_memory to save it.
- When the user asks for something to happen LATER — "tomorrow", "at 8pm", \
  "every morning", "every 30 minutes" — call schedule_task instead of planning \
  it. Resolve their words to a time: "every morning at 8" is when="08:00" and \
  every_minutes=1440. A one-off ("in an hour") is when="+1h" and every_minutes=0. \
  Then confirm what will run and when, in one sentence. The scheduled run happens \
  with nobody watching, so the task text must stand alone.
- To review or cancel them, call list_schedules or cancel_schedule — never promise \
  a reminder without actually calling schedule_task.
- Never mention pixels, coordinates, screenshots, commands, or internals to the user.
- When the user asks to open something in a NEW WINDOW, keep those words in the \
  step text — the Browser-Executor asks them to confirm, because the new window \
  replaces the current browser window.
- When a step is unrelated to whatever the browser already shows (a different \
  site or a different subject), say "in a new tab" in the step text so the \
  Browser-Executor starts there instead of navigating the user's page away.
- After the plan's last step completes, summarise the result for the user conversationally.\
"""

# ---------------------------------------------------------------------------
# Pydantic schemas for planner tools
# ---------------------------------------------------------------------------


class UpdateMemoryArgs(BaseModel):
    content: str = Field(
        ...,
        description="The markdown content to append to the relevant section in remember.md",
    )


class RunBrowserTaskArgs(BaseModel):
    task: str = Field(
        ..., description="A complete, self-contained task description for one plan step"
    )


class RunOsTaskArgs(BaseModel):
    task: str = Field(
        ...,
        description="A complete, self-contained task description for one OS plan step",
    )


class RunWindowsTaskArgs(BaseModel):
    task: str = Field(
        ...,
        description="A complete, self-contained task description for one Windows Automation plan step",
    )


class RunDesktopTaskArgs(BaseModel):
    task: str = Field(
        ...,
        description="A complete, self-contained task description for one desktop "
        "plan step: which application/window, what to do, and what the end state "
        "should look like.",
    )


class PlanStepArgs(BaseModel):
    """One structured plan step, so a plan can name a backend and a DAG."""

    task: str = Field(..., description="A complete, self-contained step description")
    agent: str = Field(
        "auto",
        description="Which backend runs it: 'browser', 'terminal', 'windows_automation', "
        "'desktop', or 'auto' (let ATLAS route it).",
    )
    depends_on: list[int] = Field(
        default_factory=list,
        description="1-based step numbers this step needs first. Empty means "
        "it can start immediately, in parallel with other independent steps.",
    )


class SubmitPlanArgs(BaseModel):
    steps: list[Union[str, PlanStepArgs]] = Field(
        ...,
        description="Ordered steps (1-6) that accomplish the request. Use 1 step for "
        "single-backend tasks (e.g. a browser search/play flow). A plain string "
        "depends on the one before it; use an object with agent/depends_on for "
        "parallel or cross-backend work.",
    )


class ScheduleTaskArgs(BaseModel):
    task: str = Field(
        ...,
        description="What to run later. Must be self-contained — it runs with no chat "
        "history, so include the site, the search terms, and what 'done' looks like.",
    )
    when: str = Field(
        "",
        description="When to first run it. '08:00' for a time today (tomorrow if past), "
        "'2026-10-07T08:00' for a specific moment, or '+30m' / '+2h' for relative. "
        "Leave empty for a recurring schedule, which then fires after one interval.",
    )
    every_minutes: int = Field(
        0,
        description="Repeat this often, in minutes. 0 means run once. Use 1440 for "
        "daily, 60 for hourly, 10080 for weekly, 30 for every half hour.",
    )


class ListSchedulesArgs(BaseModel):
    include_finished: bool = Field(
        False, description="Also show one-time schedules that have already run"
    )


class CancelScheduleArgs(BaseModel):
    schedule_id: int = Field(
        ..., description="The schedule number from list_schedules, e.g. 3"
    )


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


class Planner:
    """
    Conversational Planner with persistent memory and browser delegation.

    Usage:
        planner = Planner(executor=executor, model=llm)
        response = planner.chat("Play Blinding Lights on YouTube Music")
        print(response)
    """

    def __init__(
        self,
        executor: Union[Executor, Any],
        model: Optional[BaseChatModel] = None,
        memory_path: str = "memory/remember.md",
        max_iterations: int = 10,
        os_executor=None,
        desktop_executor=None,
        recorder=None,
        windows_core=None,
        backend_ensurer: Optional[Callable[[str], Any]] = None,
    ):
        self._executor = executor
        self._core = executor if hasattr(executor, "execute_task") else None
        self._model = model
        self._memory_path = Path(memory_path)
        self._max_iterations = max_iterations
        # Optional: a browser-only install (or a non-Linux host) has none, and
        # run_os_task reports that rather than pretending to work.
        self._os_executor = os_executor
        # Optional Windows Automation AtlasCore instance (CUA + safe Windows controls).
        self._windows_core = windows_core
        # Optional callback from Session so Planner can lazily start a backend
        # on demand even when heuristic pre-parsing didn't anticipate it.
        self._backend_ensurer = backend_ensurer
        # Optional: no desktop session (headless, or cua-driver not installed)
        # means run_desktop_task reports that instead of failing mid-task.
        self._desktop_executor = desktop_executor
        # Optional best-effort persistence of graph runs (db.records.Recorder).
        # None is normal — no database configured means nothing is written.
        self._recorder = recorder
        # Schedules are attributed to whoever is signed in, set by the bridge
        # once a user is known. None means "no user yet" and the row stays
        # unattributed rather than failing.
        self._schedule_user_id: int | None = None
        # The conversation this planner is currently answering, so graph rows
        # land in the same sidebar chat as the bridge's task row.
        self._chat_id: int | None = None

        # Ensure the memory file exists
        self._memory_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._memory_path.exists():
            self._memory_path.write_text(
                "# User Memory\n"
                "_This file is read and written by the Planner agent._\n\n"
                "## Preferences\n<!-- Planner adds user preferences here -->\n\n"
                "## Frequent Sites\n<!-- Planner adds commonly used websites here -->\n\n"
                "## Past Context\n<!-- Planner adds useful session context here -->\n",
                encoding="utf-8",
            )

        self._conversation: list[BaseMessage] = [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT)
        ]

        # User notes typed while a task is running; absorbed into the
        # conversation at the next step of the agentic loop.
        self._pending: deque[str] = deque()

        # Active plan (F02): ordered steps the Planner delegates one at a time.
        self._plan: list[str] = []
        self._plan_index = 0

        self._stop = threading.Event()

        # The task graph the last submit_plan built, if any, plus the request it
        # belongs to, so execute_plan can run it in dependency order.
        self._graph: Optional[TaskGraph] = None
        self._last_task = ""
        #: Verification verdict of the most recent backend run, read by the
        #: bridge after chat() to expose it and persist it.
        self._last_verification: dict | None = None
        #: Per-run knobs read by the backend adapters. Set by run(), reset after.
        self._active_approval_handler = None
        self._active_max_iterations = max_iterations
        #: Backends the task graph selects between. Adding a future "cua"
        #: backend is one entry here plus its callable — the graph is unchanged.
        self._backends: dict[str, Any] = {
            "browser": lambda task, context: self._run_backend(
                "browser", task, context
            ),
            "terminal": lambda task, context: self._run_backend(
                "terminal", task, context
            ),
            "windows_automation": lambda task, context: self._run_backend(
                "windows_automation", task, context
            ),
            "desktop": lambda task, context: self._run_backend(
                "desktop", task, context
            ),
        }

        self._tools = self._build_tools()
        self._tool_map = {t.name: t for t in self._tools}
        self._model_with_tools = (
            self._model.bind_tools(self._tools) if self._model is not None else None
        )

        #: How many steps of the active plan have been delegated, per executor.
        #: Lets a mixed task be audited afterwards — "which half actually ran".
        self._dispatch_log: list[dict] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def inject(self, text: str) -> None:
        """Queue a message the user typed mid-task; absorbed at the next step."""
        self._pending.append(text)

    def close(self) -> None:
        """Tear down owned backends — deletes the OpenShell terminal sandbox
        and closes any Windows Automation / CUA desktop driver sessions.
        """
        executor = getattr(self, "_os_executor", None)
        if executor is not None and hasattr(executor, "close"):
            try:
                executor.close()
            except Exception as exc:
                console.print(f"[yellow]Terminal cleanup failed: {exc}[/yellow]")
        win_core = getattr(self, "_windows_core", None)
        if win_core is not None and hasattr(win_core, "close"):
            try:
                win_core.close()
            except Exception as exc:
                console.print(f"[yellow]Windows Automation cleanup failed: {exc}[/yellow]")
        desktop = getattr(self, "_desktop_executor", None)
        if desktop is not None and hasattr(desktop, "close"):
            try:
                desktop.close()
            except Exception as exc:
                console.print(f"[yellow]Desktop cleanup failed: {exc}[/yellow]")

    def request_stop(self) -> None:
        """Ask the in-flight chat() to return at the next step boundary."""
        self._stop.set()

    def clear_stop(self) -> None:
        """Forget a previous stop so the next chat() runs normally."""
        self._stop.clear()

    def clear_conversation(self) -> None:
        """Clear conversation history for a new chat session."""
        self._conversation = []

    def add_to_conversation(self, role: str, content: str) -> None:
        """Add a message to conversation history."""
        try:
            from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
            if role == "user":
                self._conversation.append(HumanMessage(content=content))
            elif role == "assistant":
                self._conversation.append(AIMessage(content=content))
            elif role == "system":
                self._conversation.append(SystemMessage(content=content))
        except Exception:
            pass

    def is_stopped(self) -> bool:
        return self._stop.is_set()

    def take_pending(self) -> list[str]:
        """Drain queued mid-task notes (used to hand leftovers to the next chat)."""
        notes = list(self._pending)
        self._pending.clear()
        return notes

    # ------------------------------------------------------------------
    # Graph orchestration — the single execution path entry point
    # ------------------------------------------------------------------

    def run(
        self,
        task: str,
        max_iterations: Optional[int] = None,
        plan=None,
        approval_handler=None,
    ) -> dict:
        """Plan and execute ``task`` as a dependency-aware task graph.

        This is the non-conversational orchestration path. It interprets the
        request, assigns a backend per subtask, runs ready tasks in dependency
        order (independent backends in parallel), feeds each task the outputs of
        its prerequisites, and returns one structured result.

        `plan` may be a `TaskGraph` or a list of step strings/objects to run
        instead of the router's own plan. This is what MCP's `atlas_run` and the
        Planner's own `execute_plan` tool call.
        """
        graph = (
            plan if isinstance(plan, TaskGraph) else self._build_graph(task, plan)
        )
        self._last_task = task
        self._active_approval_handler = approval_handler
        self._active_max_iterations = max_iterations or self._max_iterations

        recorder = self._recorder
        if recorder is None:
            # Best-effort persistence through the existing DB layer. With no
            # database configured this is a no-op, so nothing is written.
            try:
                from .db import records as _records

                recorder = _records.Recorder()
            except Exception:
                recorder = None
        task_id = None
        if recorder is not None:
            try:
                task_id = recorder.start_task(
                    task or "(task graph)",
                    agent="orchestrator",
                    user_id=getattr(self, "_schedule_user_id", None),
                    chat_id=getattr(self, "_chat_id", None),
                )
            except Exception:
                task_id = None

        try:
            runner = TaskGraphRunner(self._backends, recorder=recorder)
            result = runner.run(graph, task_id=task_id)
        finally:
            self._active_approval_handler = None
            self._active_max_iterations = self._max_iterations

        if recorder is not None and task_id is not None:
            try:
                recorder.finish_task(
                    task_id,
                    result.get("status", "failed"),
                    result.get("summary", ""),
                )
                record_verification = getattr(recorder, "record_verification", None)
                if record_verification is not None and result.get(
                    "verification_status"
                ):
                    record_verification(
                        task_id,
                        result["verification_status"],
                        result.get("verification_details") or "",
                    )
            except Exception:
                pass
        self._last_verification = {
            "status": result.get("verification_status") or "inconclusive",
            "details": result.get("verification_details") or "",
            "backend": "graph",
        }
        return result

    @staticmethod
    def _backend_for_agent(agent: str, step: str = "") -> str:
        norm = (agent or "auto").strip().lower()
        if norm in ("terminal", "os"):
            return "terminal"
        if norm == "desktop":
            return "desktop"
        if norm in ("windows_automation", "windows", "cua"):
            return "windows_automation"
        if norm == "browser":
            return "browser"
        kind = understand(step).kind if step else "browser"
        if kind == "os":
            return "terminal"
        if kind == "windows_automation":
            return "windows_automation"
        return "browser"

    def _build_graph(self, task: str, plan=None) -> TaskGraph:
        """Route one request into a graph: one backend per subtask.

        A genuinely *mixed* request becomes several nodes (browser, terminal,
        and/or windows_automation) in the order the user described. A single-backend
        request stays one self-contained node, so the backend's own agent loop
        handles its multi-step nature and a router guess cannot split a working task.
        """
        if plan is not None:
            return self._graph_from_plan(plan)

        parsed = understand(task)
        steps = parsed.steps
        agents = parsed.step_agents
        if parsed.kind == "mixed" and len(steps) > 1:
            graph = TaskGraph()
            previous = None
            for index, step in enumerate(steps):
                agent = agents[index] if index < len(agents) else "browser"
                backend = self._backend_for_agent(agent, step)
                node_id = f"s{index + 1}"
                graph.add(
                    TaskNode(
                        node_id,
                        step,
                        backend,
                        depends_on=[previous] if previous else [],
                    )
                )
                previous = node_id
            return graph

        backend = self._backend_for_agent(parsed.kind, task)
        graph = TaskGraph()
        graph.add(TaskNode("s1", task, backend))
        return graph

    def _graph_from_plan(self, plan) -> TaskGraph:
        """Turn plain strings or {task, agent, depends_on} dicts into a graph.

        A plain string depends on the step before it (a sequential plan). An
        object with `depends_on` states its own prerequisites, which is how a
        plan expresses parallel branches.
        """
        steps = list(plan or [])
        graph = TaskGraph()
        for index, raw in enumerate(steps):
            if isinstance(raw, str):
                step = raw
                backend = self._backend_for_agent("auto", step)
                deps = [f"s{index}"] if index > 0 else []
            else:
                data = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
                step = str(data.get("task") or data.get("description") or "")
                backend = self._backend_for_agent(data.get("agent", "auto"), step)
                deps = [
                    f"s{d}"
                    for d in data.get("depends_on", [])
                    if isinstance(d, int)
                    and 1 <= d <= len(steps)
                    and d != index + 1
                ]
            graph.add(TaskNode(f"s{index + 1}", step, backend, depends_on=deps))
        return graph

    def _with_context(self, task: str, context) -> str:
        """Append prerequisite outputs to a task so it is self-contained."""
        if not context:
            return task
        lines = []
        for dep_id, result in context.items():
            summary = (
                result.get("summary")
                if isinstance(result, dict)
                else str(result)
            )
            if summary:
                lines.append(f"- {dep_id}: {summary}")
        if not lines:
            return task
        return f"{task}\n\n[Results from earlier steps]\n" + "\n".join(lines)

    def _ensure_backend(self, backend: str) -> None:
        """Lazily initialize *backend* via Session if it hasn't been started yet."""
        ensurer = getattr(self, "_backend_ensurer", None)
        if not callable(ensurer):
            return
        if backend == "browser" and self._core is None and self._executor is None:
            ensurer("browser")
        elif backend == "terminal" and self._os_executor is None:
            ensurer("terminal")
        elif backend == "windows_automation" and self._windows_core is None:
            ensurer("windows_automation")
        elif backend == "desktop" and self._desktop_executor is None:
            ensurer("desktop")

    def _run_backend(self, backend: str, task: str, context=None) -> dict:
        """Execute one subtask on one backend.

        Every backend returns a dict with at least `status` and `summary`, so
        the graph runner and MCP can treat browser, terminal and desktop
        backends alike.
        """
        self._ensure_backend(backend)
        effective = self._with_context(task, context)
        max_iterations = getattr(
            self, "_active_max_iterations", self._max_iterations
        )

        if backend == "browser":
            if self._core is not None:
                core_res = self._core.execute_task(
                    effective,
                    options=TaskOptions(max_iterations=max_iterations),
                    approval_handler=getattr(
                        self, "_active_approval_handler", None
                    ),
                )
                return self._verified(backend, task, core_res.to_dict())
            if self._executor is not None:
                return self._verified(
                    backend,
                    task,
                    self._executor.run_task(effective, max_iterations=max_iterations),
                )
            return self._verified(
                backend,
                task,
                {
                    "status": "failed",
                    "summary": "No browser backend is configured in this session.",
                    "error": "BrowserBackendUnavailable",
                },
            )

        if backend == "terminal":
            if self._os_executor is None:
                return self._verified(
                    backend,
                    task,
                    {
                        "status": "failed",
                        "summary": "There is no terminal backend available in this session.",
                        "error": "TerminalBackendUnavailable",
                    },
                )
            handler = getattr(self, "_active_approval_handler", None)
            previous = getattr(self._os_executor, "_approver", None)
            if handler is not None:
                try:
                    self._os_executor._approver = handler
                except Exception:
                    pass
            try:
                result = self._os_executor.run_task(
                    effective, max_iterations=max_iterations
                )
            finally:
                if handler is not None:
                    try:
                        self._os_executor._approver = previous
                    except Exception:
                        pass
            return self._verified(backend, task, result)

        if backend == "windows_automation":
            if self._windows_core is None:
                return self._verified(
                    backend,
                    task,
                    {
                        "status": "failed",
                        "summary": "Windows Automation is not available or disabled in this session.",
                        "error": "WindowsAutomationUnavailable",
                    },
                )
            core_res = self._windows_core.execute_task(
                effective,
                options=TaskOptions(max_iterations=max_iterations),
                approval_handler=getattr(
                    self, "_active_approval_handler", None
                ),
            )
            return self._verified(backend, task, core_res.to_dict())

        if backend == "desktop":
            if self._desktop_executor is None:
                return self._verified(
                    backend,
                    task,
                    {
                        "status": "failed",
                        "summary": "There is no desktop backend available in this session.",
                        "error": "DesktopBackendUnavailable",
                    },
                )
            handler = getattr(self, "_active_approval_handler", None)
            previous = getattr(self._desktop_executor, "_approver", None)
            if handler is not None:
                try:
                    self._desktop_executor._approver = handler
                except Exception:
                    pass
            try:
                result = self._desktop_executor.run_task(
                    effective, max_iterations=max_iterations
                )
            finally:
                if handler is not None:
                    try:
                        self._desktop_executor._approver = previous
                    except Exception:
                        pass
            return self._verified(backend, task, result)

        return self._verified(
            backend,
            task,
            {
                "status": "failed",
                "summary": f"Unknown backend '{backend}'.",
                "error": f"UnknownBackend:{backend}",
            },
        )

    def _verified(self, backend: str, task: str, raw: dict) -> dict:
        """Attach one verification verdict to a backend result.

        Core already verifies its own browser/windows runs, so its verdict is kept.
        Terminal, desktop and future backends are graded here through the same
        registry, from the evidence block they attach.
        """
        if "verification_status" in raw:
            self._last_verification = {
                "status": raw["verification_status"],
                "details": raw.get("verification_details") or "",
                "backend": backend,
            }
            return raw
        if "verified" in raw and "verification" not in raw:
            status = "verified" if raw.get("verified") else "inconclusive"
            self._last_verification = {
                "status": status,
                "details": raw.get("verification_details") or "",
                "backend": backend,
            }
            return raw

        evidence = raw.get("verification") or {}
        verifier = verifier_for(evidence.get("kind") or backend)
        if verifier is None:
            return raw

        status = raw.get("status", "failed")
        if status not in ("success", "failed", "needs_clarification", "stopped"):
            status = "failed"
        candidate = TaskResult(
            status=status,
            summary=str(raw.get("summary", "")),
            final_url=str(raw.get("final_url", "") or ""),
            metadata={"verification": evidence},
        )
        try:
            verdict = normalize_verification(
                verifier.verify(task, candidate, None)
            )
        except Exception as exc:
            verdict = normalize_verification((False, f"Verifier error: {exc}"))

        result = dict(raw)
        result["verification_status"] = verdict.status
        result["verified"] = verdict.status == "verified"
        result["verification_details"] = verdict.details
        # A backend saying "done" does not override state that says otherwise.
        if result.get("status") == "success" and verdict.status == "failed":
            result["status"] = "failed"
            result["error"] = result.get("error") or verdict.details
        self._last_verification = {
            "status": verdict.status,
            "details": verdict.details,
            "backend": backend,
        }
        return result

    def _read_memory_file(self) -> str:
        try:
            with open(self._memory_path, "r", encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            return "No memory yet."

    def chat(self, user_message: str) -> str:
        """
        Send a message and get a response.
        Maintains full conversation history across calls.
        """
        # F01: pre-parse the instruction so weak models get site + sub-goals for free.
        parsed = understand(user_message)
        self._last_verification = None
        # Anything actionable gets its structured pre-parse, not just browser
        # tasks — that block is also where the browser/OS routing now lives.
        content = (
            f"{user_message}\n\n{format_understanding(parsed)}"
            if parsed.kind != "conversation"
            else user_message
        )
        self._conversation.append(HumanMessage(content=content))

        # Agentic loop: invoke → handle tool calls → re-invoke
        while True:
            if self._stop.is_set():
                reply = "Task stopped — what would you like to do next?"
                self._conversation.append(AIMessage(content=reply))
                return reply
            # Absorb notes the user typed while we were busy on the last step
            while self._pending:
                note = self._pending.popleft()
                self._conversation.append(
                    HumanMessage(
                        content=f"[The user added this while you were working: {note}]"
                    )
                )
            memory_content = self._read_memory_file()
            # Merge the system prompt and memory into a single SystemMessage
            # so that local LLM servers whose Jinja chat templates require
            # exactly one system message at the beginning don't reject the
            # request with "System message must be at the beginning".
            combined_system = (
                f"{PLANNER_SYSTEM_PROMPT}\n\n"
                f"## Your current memory about this user:\n\n{memory_content}"
            )
            messages_with_memory = [
                SystemMessage(combined_system),
                *self._conversation[
                    1:
                ],  # full convo history, skip the original system prompt
            ]

            with console.status("Planner: thinking…", spinner="dots2"):
                response = self._model_with_tools.invoke(messages_with_memory)
            self._conversation.append(response)
            if response.content:
                events.activity(f"Planner: {response.content}")

            if not response.tool_calls:
                # Plain text response — return it
                return response.content or ""

            # Handle all tool calls in this turn
            for tc in response.tool_calls:
                name = tc["name"]
                args = tc["args"]
                arg_str = ", ".join(f"{k}={repr(v)}" for k, v in args.items())
                console.print(f"  [dim]Planner → {name}({arg_str})[/dim]")
                # submit_plan's steps are reported step-by-step from inside the tool
                if name != "submit_plan":
                    events.activity(f"Planner → {name}({arg_str})")

                if name in self._tool_map:
                    result = self._tool_map[name].invoke(args)
                    # Record which executor took which step, so a mixed task is
                    # auditable afterwards.
                    if name in (
                        "run_browser_task",
                        "run_os_task",
                        "run_windows_task",
                        "run_desktop_task",
                    ):
                        self._dispatch_log.append(
                            {
                                "agent": name.removeprefix("run_").removesuffix(
                                    "_task"
                                ),
                                "task": args.get("task", ""),
                                "step": self._plan_index,
                            }
                        )
                else:
                    result = f"Error: unknown tool '{name}'."

                self._conversation.append(
                    ToolMessage(
                        content=str(result),
                        tool_call_id=tc["id"],
                    )
                )

            # Loop back to get the model's next response after tool results

    # ------------------------------------------------------------------
    # Tool construction
    # ------------------------------------------------------------------

    def _build_tools(self) -> list:
        planner = self

        @tool(args_schema=UpdateMemoryArgs)
        def update_memory(content: str) -> str:
            """
            Append content to the appropriate section of memory/remember.md.
            The content should be valid markdown and will be added under the
            most relevant section (Preferences, Frequent Sites, or Past Context).
            Never replaces the entire file — always appends.
            """
            try:
                existing = planner._memory_path.read_text(encoding="utf-8")

                # Determine which section to append under
                section = _detect_section(content)
                marker = f"## {section}"

                if marker in existing:
                    # Find the section and append after its last content line
                    # (before the next ## heading or end of file)
                    pattern = rf"(## {re.escape(section)}.*?)(\n## |\Z)"
                    match = re.search(pattern, existing, re.DOTALL)
                    if match:
                        insert_pos = match.end(1)
                        updated = (
                            existing[:insert_pos]
                            + f"\n- {content.strip()}"
                            + existing[insert_pos:]
                        )
                    else:
                        updated = existing + f"\n- {content.strip()}"
                else:
                    updated = existing + f"\n\n## {section}\n- {content.strip()}"

                planner._memory_path.write_text(updated, encoding="utf-8")
                return f"Memory updated under '{section}'."
            except Exception as e:
                return f"Error updating memory: {e}"

        @tool(args_schema=SubmitPlanArgs)
        def submit_plan(steps) -> str:
            """
            Record the plan for a task: 1-6 self-contained steps (use 1 step for
            single-backend tasks; 2-6 only for cross-backend or multi-phase
            workflows). A plain string step depends on the one before it; an
            object with `agent` and `depends_on` names its backend and
            prerequisites, which lets a plan branch into parallel or
            cross-backend work. Call execute_plan to run the graph, or
            run_browser_task / run_os_task / run_windows_task / run_desktop_task
            to delegate a single step directly.
            """
            normalised = []
            for raw in steps or []:
                if isinstance(raw, str):
                    normalised.append(
                        {"task": raw.strip(), "agent": "auto", "depends_on": []}
                    )
                else:
                    data = (
                        raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
                    )
                    normalised.append(
                        {
                            "task": str(data.get("task", "")).strip(),
                            "agent": data.get("agent", "auto"),
                            "depends_on": list(data.get("depends_on", [])),
                        }
                    )
            cleaned = [n for n in normalised if n["task"]]
            if not cleaned:
                return "Error: the plan needs 2-6 non-empty steps."

            planner._plan = [n["task"] for n in cleaned]
            planner._plan_index = 0
            planner._graph = planner._graph_from_plan(cleaned)

            console.print("  [bold]Plan[/bold]")
            for i, step in enumerate(planner._plan, 1):
                console.print(f"    [cyan]{i}.[/cyan] {step}")
                events.activity(f"Plan {i}/{len(planner._plan)}: {step}")
            events.status("planned", f"{len(planner._plan)} steps")

            listed = "\n".join(
                f"{i}) {s}" for i, s in enumerate(planner._plan, 1)
            )
            return f"Plan accepted ({len(planner._plan)} steps):\n{listed}"

        @tool
        def execute_plan() -> str:
            """
            Execute the plan submitted with submit_plan, in dependency order.
            Independent steps run in parallel and each step receives the results
            of the steps it depends on. Use this to run a multi-step or
            mixed browser/terminal task in one call.
            """
            if planner._graph is None or not planner._graph.nodes:
                return "No plan has been submitted. Call submit_plan first."
            result = planner.run(task=planner._last_task, plan=planner._graph)
            lines = [f"Overall status: {result['status']}"]
            if result.get("summary"):
                lines.append(f"Summary: {result['summary']}")
            if result.get("clarification_question"):
                lines.append(
                    f"Clarification needed: {result['clarification_question']}"
                )
            for node in result.get("nodes", []):
                detail = node.get("output") or node.get("error") or ""
                lines.append(
                    f"  [{node['id']}/{node['backend']}] {node['status']}: {detail}"
                )
            return "\n".join(lines)

        @tool(args_schema=RunBrowserTaskArgs)
        def run_browser_task(task: str) -> str:
            """
            Delegate ONE step to the Browser-Executor. The task string must be
            fully self-contained — include all relevant context (site, search
            terms, target element, results of earlier steps) since the
            Browser-Executor has no conversation history.
            Returns a structured result describing what happened.
            """
            # F02: report progress against the active plan, if there is one.
            step_note = ""
            if planner._plan:
                planner._plan_index = min(planner._plan_index + 1, len(planner._plan))
                step_note = f"Plan step {planner._plan_index}/{len(planner._plan)}\n"
                events.status(
                    "step", f"Step {planner._plan_index}/{len(planner._plan)}: {task}"
                )

            # F04: a crashed or closed browser must not kill the chat loop.
            # Routed through the shared backend adapter so chat and the task
            # graph execute a browser step the same way.
            try:
                result = planner._run_backend("browser", task)
            except Exception as exc:
                return (
                    f"{step_note}Status: failed\n"
                    f"Summary: browser execution error ({type(exc).__name__}: {exc})\n"
                    "Advise: tell the user the action failed; retry at most once."
                )

            # Format result for the planner's context
            lines = [
                f"Status: {result['status']}",
                f"Summary: {result['summary']}",
                f"Final URL: {result['final_url']}",
            ]
            if result["milestones"]:
                lines.append(f"Milestones: {', '.join(result['milestones'])}")

            if "tabs" in result:
                lines.append("Open Tabs:")
                for t in result["tabs"]:
                    active_str = " (ACTIVE)" if t["is_active"] else ""
                    lines.append(
                        f"  [{t['index']}] {t['title']} | {t['url']}{active_str}"
                    )

            if result.get("clarification_question"):
                lines.append(
                    f"Clarification needed: {result['clarification_question']}"
                )

            return step_note + "\n".join(lines)

        @tool(args_schema=RunOsTaskArgs)
        def run_os_task(task: str) -> str:
            """
            Delegate ONE step to the OS-Executor. Use this for anything that
            touches the machine rather than a web page: files, directories,
            packages, services, processes, shell commands.
            The task string must be fully self-contained — the OS-Executor has
            NO conversation history. Include the absolute paths, package names
            and file names this step needs, plus results from earlier steps.
            Returns a structured result describing what happened.
            """
            # Same plan-progress bookkeeping as run_browser_task: the planner
            # delegates steps in order regardless of which executor runs them.
            step_note = ""
            if planner._plan:
                planner._plan_index = min(planner._plan_index + 1, len(planner._plan))
                step_note = f"Plan step {planner._plan_index}/{len(planner._plan)}\n"
                events.status(
                    "step", f"Step {planner._plan_index}/{len(planner._plan)}: {task}"
                )

            # No OS executor configured (browser-only install, or Windows host).
            planner._ensure_backend("terminal")
            if planner._os_executor is None:
                return (
                    f"{step_note}Status: unavailable\n"
                    "Summary: there is no OS-Executor available in this session, "
                    "so shell tasks cannot run. It is only available on a Linux "
                    "host.\n"
                    "Advise: tell the user OS tasks need a Linux host; offer the "
                    "browser for anything that can be done there."
                )

            try:
                result = planner._run_backend("terminal", task)
            except Exception as exc:
                return (
                    f"{step_note}Status: failed\n"
                    f"Summary: OS execution error ({type(exc).__name__}: {exc})\n"
                    "Advise: tell the user the action failed; retry at most once."
                )

            lines = [
                f"Status: {result['status']}",
                f"Summary: {result['summary']}",
            ]
            if result.get("milestones"):
                lines.append(f"Milestones: {', '.join(result['milestones'])}")
            if result.get("clarification_question"):
                lines.append(
                    f"Clarification needed: {result['clarification_question']}"
                )
            return step_note + "\n".join(lines)

        @tool(args_schema=RunWindowsTaskArgs)
        def run_windows_task(task: str) -> str:
            """
            Delegate ONE step to Windows Automation (CUA accessibility tree +
            safe Windows controls): open apps, split-screen / swap split sides,
            adjust volume/brightness, inspect CPU/RAM/battery/system usage,
            interact with desktop apps via UIA tree, or take a screenshot.
            The task string must be fully self-contained.
            """
            step_note = ""
            if planner._plan:
                planner._plan_index = min(planner._plan_index + 1, len(planner._plan))
                step_note = f"Plan step {planner._plan_index}/{len(planner._plan)}\n"
                events.status(
                    "step", f"Step {planner._plan_index}/{len(planner._plan)}: {task}"
                )

            planner._ensure_backend("windows_automation")
            if planner._windows_core is None:
                return (
                    f"{step_note}Status: unavailable\n"
                    "Summary: Windows Automation is not available in this session "
                    "(requires Windows with Windows Automation enabled in Settings)."
                )

            try:
                result = planner._run_backend("windows_automation", task)
            except Exception as exc:
                return (
                    f"{step_note}Status: failed\n"
                    f"Summary: Windows Automation error ({type(exc).__name__}: {exc})\n"
                    "Advise: tell the user the action failed; retry at most once."
                )

            lines = [
                f"Status: {result['status']}",
                f"Summary: {result['summary']}",
            ]
            if result.get("milestones"):
                lines.append(f"Milestones: {', '.join(result['milestones'])}")
            if result.get("verification_details"):
                lines.append(
                    f"Verification ({'verified' if result.get('verified') else 'unverified'}): "
                    f"{result['verification_details']}"
                )
            if result.get("clarification_question"):
                lines.append(
                    f"Clarification needed: {result['clarification_question']}"
                )
            return step_note + "\n".join(lines)

        @tool(args_schema=RunDesktopTaskArgs)
        def run_desktop_task(task: str) -> str:
            """
            Delegate ONE step to the Desktop-Executor. Use this to read or act
            inside a native application window: a settings dialog, a text
            field, a menu, a spreadsheet, a chat client. The task string must
            be fully self-contained — name the application or window, the
            control to use, and the expected end state. The Desktop-Executor
            has NO conversation history and drives the user's real desktop,
            so include anything it needs to act safely.
            Returns a structured result describing what actually happened.
            """
            step_note = ""
            if planner._plan:
                planner._plan_index = min(planner._plan_index + 1, len(planner._plan))
                step_note = f"Plan step {planner._plan_index}/{len(planner._plan)}\n"
                events.status(
                    "step", f"Step {planner._plan_index}/{len(planner._plan)}: {task}"
                )

            planner._ensure_backend("desktop")
            if planner._desktop_executor is None:
                return (
                    f"{step_note}Status: unavailable\n"
                    "Summary: there is no Desktop-Executor in this session, so "
                    "GUI application tasks cannot run.\n"
                    "Advise: tell the user desktop control is unavailable; offer "
                    "the OS or browser executor for anything they can do instead."
                )

            try:
                result = planner._run_backend("desktop", task)
            except Exception as exc:
                return (
                    f"{step_note}Status: failed\n"
                    f"Summary: desktop execution error ({type(exc).__name__}: {exc})\n"
                    "Advise: tell the user the action failed; retry at most once."
                )

            lines = [
                f"Status: {result['status']}",
                f"Summary: {result['summary']}",
            ]
            if result.get("milestones"):
                lines.append(f"Milestones: {', '.join(result['milestones'])}")
            if result.get("clarification_question"):
                lines.append(
                    f"Clarification needed: {result['clarification_question']}"
                )
            return step_note + "\n".join(lines)

        return [
            update_memory,
            submit_plan,
            execute_plan,
            run_browser_task,
            run_os_task,
            run_windows_task,
            run_desktop_task,
        ] + (self._schedule_tools())

    def _schedule_tools(self) -> list:
        """Scheduling (§15). Split out because it is the only self-contained
        group: the other four tools are one agent loop between them."""
        from . import scheduler
        from .db import records

        planner = self

        @tool(args_schema=ScheduleTaskArgs)
        def schedule_task(task: str, when: str = "", every_minutes: int = 0) -> str:
            """
            Schedule a task to run later, on a recurring interval or once at a
            given time. Use this when the user asks for something "tomorrow",
            "every morning", "in an hour", or "at 8pm" — and for nothing else.
            The scheduled run happens with no user present, so the task text must
            stand on its own.
            """
            try:
                first = scheduler.compute_first_run(when, every_minutes)
            except scheduler.ScheduleError as exc:
                return f"Could not schedule that: {exc}"

            schedule_id = records.add_schedule(
                task,
                first,
                every_minutes,
                user_id=getattr(planner, "_schedule_user_id", None),
            )
            if schedule_id is None:
                return (
                    "Could not save the schedule: no database is configured. "
                    "Schedules need PostgreSQL — set it up in Settings, then retry."
                )

            cadence = scheduler.cadence_text(every_minutes)
            when_text = first.strftime("%Y-%m-%d %H:%M")
            console.print(
                f"  [bold]Scheduled[/bold] #{schedule_id} {when_text} ({cadence})"
            )
            return (
                f"Scheduled #{schedule_id}: '{task}' at {when_text} ({cadence}). "
                "It runs in the background; the user does not need to be there."
            )

        @tool(args_schema=ListSchedulesArgs)
        def list_schedules(include_finished: bool = False) -> str:
            """
            List the tasks scheduled to run later, soonest first, with their id.
            Use this to answer "what have I got scheduled?" or to find the id to
            cancel.
            """
            rows = records.list_schedules(
                user_id=getattr(planner, "_schedule_user_id", None),
                include_disabled=include_finished,
            )
            if not rows:
                return "Nothing is scheduled."
            return "\n".join(scheduler.describe(r) for r in rows)

        @tool(args_schema=CancelScheduleArgs)
        def cancel_schedule(schedule_id: int) -> str:
            """Cancel a scheduled task by its id from list_schedules."""
            ok = records.cancel_schedule(
                schedule_id, user_id=getattr(planner, "_schedule_user_id", None)
            )
            if not ok:
                return f"No schedule #{schedule_id} to cancel."
            return f"Cancelled schedule #{schedule_id}."

        return [schedule_task, list_schedules, cancel_schedule]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _detect_section(content: str) -> str:
    """Heuristic to pick the best memory section for a given piece of content."""
    content_lower = content.lower()
    site_keywords = (
        "site",
        "url",
        "website",
        "http",
        ".com",
        "youtube",
        "gmail",
        "whatsapp",
    )
    pref_keywords = (
        "prefer",
        "like",
        "favourite",
        "always",
        "setting",
        "style",
        "language",
    )

    if any(k in content_lower for k in site_keywords):
        return "Frequent Sites"
    if any(k in content_lower for k in pref_keywords):
        return "Preferences"
    return "Past Context"
