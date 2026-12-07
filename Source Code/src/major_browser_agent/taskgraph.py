"""
taskgraph.py — a small dependency-aware task graph for ATLAS backends.

The Planner turns one user request into a graph of subtasks, each bound to a
backend (``"browser"`` or ``"terminal"``), and this module runs them:

  * in dependency order — a node only runs once every prerequisite completed;
  * in parallel *when it is safe* — independent nodes on **different** backends
    run at the same time, while nodes that share a stateful backend (one
    Playwright browser, one OpenShell sandbox) are serialised;
  * without passing invalid input downstream — when a prerequisite fails,
    is blocked, or needs clarification, its dependents are marked ``blocked``
    and never run.

It is deliberately not a workflow engine. No persistence, no retries, no
dynamic re-planning: a graph is a list of nodes and a runner. Persistence stays
in ``db.records`` and re-planning stays in the Planner, both of which already
exist.

Backends are plain callables::

    backend(task: str, context: dict[str, dict]) -> dict

``context`` maps a prerequisite node id to its result dict, so a dependent task
receives the outputs it asked for instead of hidden global state.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

from . import events

# ---------------------------------------------------------------------------
# Lifecycle states
# ---------------------------------------------------------------------------

PENDING = "pending"
READY = "ready"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"
BLOCKED = "blocked"
CANCELLED = "cancelled"

TERMINAL_STATES = frozenset({COMPLETED, FAILED, BLOCKED, CANCELLED})


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class TaskNode:
    """One subtask: what to do, which backend does it, what it needs first.

    Kept as a plain class rather than a pydantic model because it is a runtime
    object mutated in place by the runner, and its identity is ``id``.
    """

    __slots__ = (
        "id",
        "task",
        "backend",
        "depends_on",
        "status",
        "inputs",
        "result",
        "output",
        "error",
        "needs_approval",
        "approved",
        "needs_clarification",
        "verification_status",
        "created_at",
        "started_at",
        "finished_at",
    )

    def __init__(
        self,
        id: str,
        task: str,
        backend: str,
        depends_on: list[str] | None = None,
        inputs: dict | None = None,
    ):
        self.id = id
        self.task = task
        self.backend = backend
        self.depends_on = list(depends_on or [])
        self.status = PENDING
        self.inputs = dict(inputs or {})
        self.result: dict | None = None
        self.output = ""
        self.error = ""
        self.needs_approval = False
        self.approved: bool | None = None
        self.needs_clarification = False
        self.verification_status = ""
        self.created_at = _now()
        self.started_at = ""
        self.finished_at = ""

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL_STATES

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "backend": self.backend,
            "task": self.task,
            "depends_on": list(self.depends_on),
            "status": self.status,
            "output": self.output,
            "error": self.error,
            "needs_clarification": self.needs_clarification,
            "verification_status": self.verification_status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"TaskNode(id={self.id!r}, backend={self.backend!r}, status={self.status})"


class TaskGraph:
    """An ordered collection of :class:`TaskNode` with a DAG dependency model."""

    def __init__(self, nodes: list[TaskNode] | None = None):
        self.nodes: list[TaskNode] = list(nodes or [])

    def add(self, node: TaskNode) -> TaskNode:
        if self.get_node(node.id) is not None:
            raise ValueError(f"duplicate task id: {node.id!r}")
        self.nodes.append(node)
        return node

    def __len__(self) -> int:
        return len(self.nodes)

    def __iter__(self):
        return iter(self.nodes)

    def get_node(self, nid: str) -> TaskNode | None:
        return {n.id: n for n in self.nodes}.get(nid)

    def validate(self) -> None:
        """Raise ValueError on duplicate ids, unknown deps, or a cycle."""
        ids = [n.id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("task graph has duplicate node ids")
        known = set(ids)
        for node in self.nodes:
            for dep in node.depends_on:
                if dep == node.id:
                    raise ValueError(f"task '{node.id}' depends on itself")
                if dep not in known:
                    raise ValueError(
                        f"task '{node.id}' depends on unknown task '{dep}'"
                    )

        # Kahn's algorithm — a cycle means the graph can never make progress.
        indegree = {n.id: 0 for n in self.nodes}
        for node in self.nodes:
            for dep in node.depends_on:
                indegree[node.id] += 1
        queue = [nid for nid, deg in indegree.items() if deg == 0]
        seen = 0
        while queue:
            nid = queue.pop()
            seen += 1
            for node in self.nodes:
                if nid in node.depends_on:
                    indegree[node.id] -= 1
                    if indegree[node.id] == 0:
                        queue.append(node.id)
        if seen != len(self.nodes):
            raise ValueError("task graph contains a dependency cycle")

    def ready(self) -> list[TaskNode]:
        """Pending nodes whose every prerequisite has completed successfully."""
        out = []
        for node in self.nodes:
            if node.status != PENDING:
                continue
            if all(
                self.get_node(d) is not None and self.get_node(d).status == COMPLETED
                for d in node.depends_on
            ):
                out.append(node)
        return out

    def unmet_dependencies(self, node: TaskNode) -> bool:
        """True when a prerequisite can never complete (failed/blocked/cancelled
        or asked for clarification), so this node must not run."""
        for dep in node.depends_on:
            d = self.get_node(dep)
            if d is None:
                return True
            if d.status in (FAILED, BLOCKED, CANCELLED):
                return True
            if d.needs_clarification:
                return True
        return False

    def is_finished(self) -> bool:
        return all(n.terminal for n in self.nodes)


class TaskGraphRunner:
    """Runs a TaskGraph over a set of named backends.

    ``backends`` maps a backend name to ``callable(task, context) -> dict``.
    ``recorder`` is an optional ``db.records.Recorder``-like object; when given
    and ``task_id`` is known, each node is logged as one execution action.
    """

    def __init__(
        self,
        backends: dict,
        recorder=None,
        per_backend_limit: int = 1,
    ):
        self._backends = dict(backends)
        self._recorder = recorder
        # Browser and terminal backends own long-lived state (a page, a sandbox)
        # and share the process-wide approval approver, so at most one node per
        # backend runs at a time. Parallelism comes from *different* backends.
        self._per_backend = max(1, int(per_backend_limit))

    # -- scheduling ---------------------------------------------------------

    def _select_wave(self, ready: list[TaskNode]) -> list[TaskNode]:
        """One ready node per backend — independent backends run together,
        nodes competing for the same stateful backend do not."""
        counts: dict[str, int] = {}
        wave: list[TaskNode] = []
        for node in ready:
            used = counts.get(node.backend, 0)
            if used >= self._per_backend:
                continue
            counts[node.backend] = used + 1
            wave.append(node)
        return wave

    def _mark_blocked(self, graph: TaskGraph) -> None:
        changed = True
        while changed:
            changed = False
            for node in graph:
                if node.status != PENDING:
                    continue
                if graph.unmet_dependencies(node):
                    node.status = BLOCKED
                    node.error = "a dependency did not complete successfully"
                    node.finished_at = _now()
                    changed = True

    def run(self, graph: TaskGraph, task_id=None) -> dict:
        graph.validate()
        if not graph.nodes:
            return summarize_graph(graph)
        while True:
            self._mark_blocked(graph)
            ready = self._select_wave(graph.ready())
            if not ready:
                break
            self._run_wave(graph, ready, task_id)
        self._mark_blocked(graph)
        return summarize_graph(graph)

    def _run_wave(self, graph: TaskGraph, wave: list[TaskNode], task_id) -> None:
        if not wave:
            return
        if len(wave) == 1:
            self._run_node(graph, wave[0], task_id)
            return

        # Playwright's Sync API is bound to the greenlet/thread that started it,
        # so any browser node in a parallel wave must stay on the calling thread
        # while non-browser nodes execute concurrently in worker threads.
        browser_nodes = [node for node in wave if node.backend == "browser"]
        other_nodes = [node for node in wave if node.backend != "browser"]

        if not other_nodes:
            for node in browser_nodes:
                self._run_node(graph, node, task_id)
            return

        with ThreadPoolExecutor(
            max_workers=len(other_nodes), thread_name_prefix="atlas-task"
        ) as pool:
            futures = [
                pool.submit(self._run_node, graph, node, task_id)
                for node in other_nodes
            ]
            for node in browser_nodes:
                self._run_node(graph, node, task_id)
            for future in futures:
                # Each node records its own failure; surface only unexpected
                # runner-level explosions so one bad node cannot abort the wave.
                try:
                    future.result()
                except Exception:
                    pass

    def _run_node(self, graph: TaskGraph, node: TaskNode, task_id) -> None:
        node.status = RUNNING
        node.started_at = _now()
        events.status("running", f"[{node.backend}] {node.task}")

        backend = self._backends.get(node.backend)
        if backend is None:
            node.status = FAILED
            node.error = f"no backend named '{node.backend}'"
            node.finished_at = _now()
            events.status("failed", f"[{node.backend}] backend unavailable")
            self._log(task_id, node)
            return

        context = {}
        for dep_id in node.depends_on:
            dep = graph.get_node(dep_id)
            if dep is not None and dep.result is not None:
                context[dep_id] = dep.result

        try:
            raw = backend(node.task, context)
            result = raw if isinstance(raw, dict) else {"summary": str(raw)}
        except Exception as exc:
            node.status = FAILED
            node.error = f"{type(exc).__name__}: {exc}"
            node.result = {"status": "failed", "summary": node.error}
            node.finished_at = _now()
            events.status("failed", f"[{node.backend}] {node.error}")
            self._log(task_id, node)
            return

        node.result = result
        node.output = str(result.get("summary", ""))
        node.verification_status = str(result.get("verification_status") or "")
        status = result.get("status", "success")
        # A backend that reported success but whose own verification said the
        # outcome did not happen is a failed node, not a completed one.
        if node.verification_status == "failed" and status in ("success", "completed"):
            status = "failed"
            node.error = str(
                result.get("verification_details")
                or result.get("error")
                or "verification failed"
            )
            result = {**result, "status": "failed", "error": node.error}
            node.result = result
        if status in ("success", "completed"):
            node.status = COMPLETED
        elif status == "needs_clarification":
            node.status = COMPLETED
            node.needs_clarification = True
        elif status == "stopped":
            node.status = CANCELLED
        else:
            node.status = FAILED
            node.error = str(result.get("error") or node.output or status)

        node.finished_at = _now()
        events.status(node.status, f"[{node.backend}] {node.output or node.error}")
        self._log(task_id, node)

    def _log(self, task_id, node: TaskNode) -> None:
        if self._recorder is None or task_id is None:
            return
        try:
            self._recorder.log_action(
                task_id,
                f"[{node.backend}] {node.task}",
                agent_type=node.backend,
                status="completed" if node.status == COMPLETED else "failed",
                error=node.error or None,
            )
        except Exception:
            pass


def summarize_graph(graph: TaskGraph) -> dict:
    """Fold a run graph into one structured result the Planner/MCP can return."""
    nodes = list(graph)
    hard_failure = any(n.status == FAILED for n in nodes)
    blocked = any(n.status == BLOCKED for n in nodes)
    clarified = any(n.needs_clarification for n in nodes)
    cancelled = any(n.status == CANCELLED for n in nodes)

    # A real failure is the headline; otherwise a clarification request that a
    # blocker is waiting on is what the user must answer. Blocked-because-of-a
    # -clarification therefore reports as clarification, not failure.
    if hard_failure or (blocked and not clarified):
        status = "failed"
    elif clarified:
        status = "needs_clarification"
    elif cancelled:
        status = "stopped"
    else:
        status = "success"

    produced = [n for n in nodes if n.result is not None]
    primary = produced[-1].result if produced else {}
    primary = primary or {}

    if len(nodes) == 1:
        summary = nodes[0].output or ("Task failed." if status == "failed" else "")
    else:
        parts = [
            f"{n.id} ({n.backend}): {n.output}"
            for n in nodes
            if n.output
        ]
        summary = (
            "; ".join(parts)
            if parts
            else ("Task failed." if status == "failed" else "")
        )

    clarification = next(
        (
            (n.result or {}).get("clarification_question")
            for n in nodes
            if n.needs_clarification
        ),
        None,
    )
    error = next((n.error for n in nodes if n.error), "")

    statuses = [n.verification_status for n in produced if n.verification_status]
    if "failed" in statuses:
        verification_status = "failed"
    elif statuses and all(s == "verified" for s in statuses):
        verification_status = "verified"
    else:
        verification_status = "inconclusive"

    return {
        "status": status,
        "summary": summary,
        "milestones": [
            f"{n.id}:{n.status}" for n in nodes
        ],
        "final_url": primary.get("final_url", ""),
        "tabs": primary.get("tabs", []),
        "clarification_question": clarification,
        "verified": verification_status == "verified",
        "verification_status": verification_status,
        "verification_details": primary.get("verification_details"),
        "error": error,
        "nodes": [n.as_dict() for n in nodes],
    }


# Alias kept for callers that prefer the explicit name.
graph_result = summarize_graph

__all__ = [
    "PENDING",
    "READY",
    "RUNNING",
    "COMPLETED",
    "FAILED",
    "BLOCKED",
    "CANCELLED",
    "TERMINAL_STATES",
    "TaskNode",
    "TaskGraph",
    "TaskGraphRunner",
    "summarize_graph",
    "graph_result",
]