"""Tests for the dependency-aware task graph.

These drive the graph runner directly with tiny fake backends, so the
scheduling rules (order, parallelism, failure propagation, context) are pinned
without a browser or a sandbox.
"""

from __future__ import annotations

import threading

import pytest

from major_browser_agent.taskgraph import (
    BLOCKED,
    COMPLETED,
    FAILED,
    TaskGraph,
    TaskGraphRunner,
    TaskNode,
)


def _ok(name):
    def backend(task, context):
        return {"status": "success", "summary": name or task}

    return backend


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def test_duplicate_ids_rejected():
    graph = TaskGraph()
    graph.add(TaskNode("s1", "a", "browser"))
    with pytest.raises(ValueError):
        graph.add(TaskNode("s1", "b", "browser"))


def test_unknown_dependency_rejected():
    graph = TaskGraph()
    graph.add(TaskNode("s1", "a", "browser", depends_on=["nope"]))
    with pytest.raises(ValueError):
        graph.validate()


def test_cycle_rejected():
    graph = TaskGraph()
    graph.add(TaskNode("s1", "a", "browser", depends_on=["s2"]))
    graph.add(TaskNode("s2", "b", "browser", depends_on=["s1"]))
    with pytest.raises(ValueError):
        graph.validate()


# ---------------------------------------------------------------------------
# Ordering, sequentiality, parallelism
# ---------------------------------------------------------------------------


def test_dependent_tasks_run_in_order():
    order = []

    def make(name):
        def backend(task, context):
            order.append(name)
            return {"status": "success", "summary": name}

        return backend

    graph = TaskGraph()
    graph.add(TaskNode("s1", "first", "browser"))
    graph.add(TaskNode("s2", "second", "browser", depends_on=["s1"]))
    graph.add(TaskNode("s3", "third", "browser", depends_on=["s2"]))

    runner = TaskGraphRunner(
        {"browser": lambda t, c: make(t)(t, c)}
    )
    result = runner.run(graph)

    assert order == ["first", "second", "third"]
    assert result["status"] == "success"


def test_independent_backends_run_in_parallel():
    barrier = threading.Barrier(2, timeout=5)

    def backend(task, context):
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            return {"status": "failed", "summary": "ran serially"}
        return {"status": "success", "summary": task}

    graph = TaskGraph()
    graph.add(TaskNode("s1", "browse", "browser"))
    graph.add(TaskNode("s2", "shell", "terminal"))

    result = TaskGraphRunner({"browser": backend, "terminal": backend}).run(graph)
    assert result["status"] == "success"


def test_same_backend_is_serialised():
    active = 0
    peak = 0
    lock = threading.Lock()

    def backend(task, context):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        import time

        time.sleep(0.02)
        with lock:
            active -= 1
        return {"status": "success", "summary": task}

    graph = TaskGraph()
    graph.add(TaskNode("s1", "a", "browser"))
    graph.add(TaskNode("s2", "b", "browser"))

    TaskGraphRunner({"browser": backend}).run(graph)
    assert peak == 1


def test_output_propagates_to_dependent():
    seen = {}

    def first(task, context):
        return {"status": "success", "summary": "the value is 42"}

    def second(task, context):
        seen.update(context)
        return {"status": "success", "summary": "used " + context["s1"]["summary"]}

    class Switch:
        def __call__(self, task, context):
            return first(task, context) if task == "produce" else second(task, context)

    graph = TaskGraph()
    graph.add(TaskNode("s1", "produce", "browser"))
    graph.add(TaskNode("s2", "consume", "browser", depends_on=["s1"]))

    result = TaskGraphRunner({"browser": Switch()}).run(graph)
    assert result["status"] == "success"
    assert "s1" in seen
    assert "42" in result["summary"]


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------


def test_failed_dependency_blocks_dependents():
    ran = []

    def failing(task, context):
        return {"status": "failed", "summary": "boom"}

    def dependent(task, context):
        ran.append(task)
        return {"status": "success", "summary": "should not run"}

    graph = TaskGraph()
    graph.add(TaskNode("s1", "fail", "browser"))
    graph.add(TaskNode("s2", "after", "browser", depends_on=["s1"]))

    result = TaskGraphRunner(
        {"browser": lambda t, c: failing(t, c) if t == "fail" else dependent(t, c)}
    ).run(graph)

    assert ran == []
    assert graph.get_node("s2").status == BLOCKED
    assert result["status"] == "failed"


def test_backend_exception_marks_node_failed():
    def exploding(task, context):
        raise RuntimeError("kaboom")

    graph = TaskGraph()
    graph.add(TaskNode("s1", "x", "browser"))

    result = TaskGraphRunner({"browser": exploding}).run(graph)
    assert graph.get_node("s1").status == FAILED
    assert "kaboom" in graph.get_node("s1").error
    assert result["status"] == "failed"


def test_unknown_backend_fails_honestly():
    graph = TaskGraph()
    graph.add(TaskNode("s1", "x", "cua"))

    result = TaskGraphRunner({"browser": _ok("b")}).run(graph)
    assert result["status"] == "failed"
    assert graph.get_node("s1").status == FAILED


def test_needs_clarification_blocks_dependents():
    def clarify(task, context):
        return {
            "status": "needs_clarification",
            "summary": "which file?",
            "clarification_question": "which file?",
        }

    ran = []

    def dependent(task, context):
        ran.append(task)
        return {"status": "success", "summary": "nope"}

    graph = TaskGraph()
    graph.add(TaskNode("s1", "ask", "browser"))
    graph.add(TaskNode("s2", "after", "browser", depends_on=["s1"]))

    result = TaskGraphRunner(
        {"browser": lambda t, c: clarify(t, c) if t == "ask" else dependent(t, c)}
    ).run(graph)

    assert ran == []
    assert result["status"] == "needs_clarification"
    assert result["clarification_question"] == "which file?"


def test_completed_nodes_still_finalise():
    graph = TaskGraph()
    graph.add(TaskNode("s1", "x", "browser"))
    TaskGraphRunner({"browser": _ok("done")}).run(graph)
    assert graph.get_node("s1").status == COMPLETED


def test_browser_nodes_stay_on_caller_thread_while_other_backends_run_in_parallel():
    caller_tid = threading.get_ident()
    seen_threads: dict[str, int] = {}

    def browser_fn(task, context):
        seen_threads[task] = threading.get_ident()
        return {"status": "success", "summary": "b"}

    def other_fn(task, context):
        seen_threads[task] = threading.get_ident()
        return {"status": "success", "summary": "w"}

    graph = TaskGraph()
    graph.add(TaskNode("s1", "browse-step", "browser"))
    graph.add(TaskNode("s2", "windows-step", "windows_automation"))

    result = TaskGraphRunner(
        {"browser": browser_fn, "windows_automation": other_fn}
    ).run(graph)

    assert result["status"] == "success"
    assert seen_threads["browse-step"] == caller_tid
    assert seen_threads["windows-step"] != caller_tid