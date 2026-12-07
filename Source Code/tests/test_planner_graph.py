"""Tests for the Planner's task-graph orchestration path.

The Planner owns the graph; these tests use tiny backend stubs so ordering,
backend selection, context passing, approval threading and teardown are checked
without a real browser or a real sandbox.
"""

from __future__ import annotations

import threading

from major_browser_agent.planner import Planner


# ---------------------------------------------------------------------------
# Backend stubs
# ---------------------------------------------------------------------------


class StubBrowser:
    def __init__(self):
        self.calls: list[str] = []
        self.closed = False

    def run_task(self, task, max_iterations=10):
        self.calls.append(task)
        return {
            "status": "success",
            "summary": f"did: {task}",
            "milestones": [],
            "final_url": "https://example.com",
            "tabs": [],
            "clarification_question": None,
        }

    def close(self):
        self.closed = True


class StubTerminal:
    def __init__(self):
        self.calls: list[str] = []
        self.closed = False
        self._approver = None

    def run_task(self, task, max_iterations=10):
        self.calls.append(task)
        return {
            "status": "success",
            "summary": f"os did: {task}",
            "milestones": [],
            "clarification_question": None,
        }

    def close(self):
        self.closed = True


class FakeCore:
    """A browser backend exposing ATLAS Core's execute_task shape."""

    def __init__(self):
        self.seen_handlers = []

    def execute_task(self, task, options=None, approval_handler=None):
        self.seen_handlers.append(approval_handler)
        return self

    def to_dict(self):
        return {
            "status": "success",
            "summary": "core ran",
            "milestones": [],
            "final_url": "",
            "tabs": [],
            "clarification_question": None,
            "verified": False,
            "verification_details": None,
            "error": None,
        }


def _planner(browser=None, terminal=None):
    executor = browser if browser is not None else StubBrowser()
    return Planner(executor=executor, model=None, os_executor=terminal)


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


def test_browser_task_selects_browser_backend():
    planner = _planner(browser=StubBrowser(), terminal=StubTerminal())
    graph = planner._build_graph("open example.com")
    assert [n.backend for n in graph] == ["browser"]


def test_os_task_selects_terminal_backend():
    planner = _planner(terminal=StubTerminal())
    graph = planner._build_graph("install ripgrep on my machine")
    assert [n.backend for n in graph] == ["terminal"]


def test_mixed_task_splits_into_backend_nodes():
    planner = _planner(browser=StubBrowser(), terminal=StubTerminal())
    graph = planner._build_graph("write a file and then open the website")
    backends = [n.backend for n in graph]
    assert "terminal" in backends and "browser" in backends
    assert graph.get_node("s2").depends_on == ["s1"]


def test_no_terminal_backend_keeps_os_task_on_terminal():
    # An OS task must not be silently rerouted into the browser. Without a
    # terminal backend it fails honestly instead.
    planner = _planner(browser=StubBrowser(), terminal=None)
    graph = planner._build_graph("delete a database record")
    assert [n.backend for n in graph] == ["terminal"]
    result = planner.run("delete a database record", plan=graph)
    assert result["status"] == "failed"
    assert "terminal" in result["error"].lower()


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def _hybrid_plan():
    return [
        {"task": "write the file", "agent": "terminal"},
        {"task": "open the site", "agent": "browser", "depends_on": [1]},
        {"task": "write a log", "agent": "terminal", "depends_on": [2]},
    ]


def test_hybrid_plan_runs_in_dependency_order():
    browser, terminal = StubBrowser(), StubTerminal()
    planner = _planner(browser=browser, terminal=terminal)

    result = planner.run("hybrid job", plan=_hybrid_plan())

    assert result["status"] == "success"
    assert terminal.calls[0].startswith("write the file")
    assert browser.calls[0].startswith("open the site")
    assert terminal.calls[1].startswith("write a log")


def test_dependent_receives_dependency_output():
    browser, terminal = StubBrowser(), StubTerminal()
    planner = _planner(browser=browser, terminal=terminal)

    planner.run("hybrid job", plan=_hybrid_plan())

    assert "write the file" in browser.calls[0]
    assert "[Results from earlier steps]" in browser.calls[0]


def test_parallel_branches_execute_concurrently():
    barrier = threading.Barrier(2, timeout=5)
    browser, terminal = StubBrowser(), StubTerminal()
    browser_run = browser.run_task
    terminal_run = terminal.run_task

    def wrapped(original):
        def run(task, max_iterations=10):
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                return {"status": "failed", "summary": "serial"}
            return original(task, max_iterations)

        return run

    browser.run_task = wrapped(browser_run)
    terminal.run_task = wrapped(terminal_run)

    plan = [
        {"task": "browse", "agent": "browser"},
        {"task": "shell", "agent": "terminal"},
    ]
    result = _planner(browser=browser, terminal=terminal).run("parallel", plan=plan)
    assert result["status"] == "success"


def test_failed_dependency_blocks_rest_of_chain():
    browser, terminal = StubBrowser(), StubTerminal()

    def fail(task, max_iterations=10):
        return {"status": "failed", "summary": "no file"}

    terminal.run_task = fail
    planner = _planner(browser=browser, terminal=terminal)

    result = planner.run("hybrid job", plan=_hybrid_plan())

    assert result["status"] == "failed"
    assert browser.calls == []  # dependent browser node must not run


# ---------------------------------------------------------------------------
# Approval threading
# ---------------------------------------------------------------------------


def test_approval_handler_reaches_browser_backend():
    core = FakeCore()
    planner = _planner(browser=core, terminal=None)

    def handler(action, detail):
        return True

    planner.run("open something", approval_handler=handler)
    assert core.seen_handlers and core.seen_handlers[-1] is handler


# ---------------------------------------------------------------------------
# Teardown
# ---------------------------------------------------------------------------


def test_planner_close_closes_terminal_backend():
    terminal = StubTerminal()
    _planner(terminal=terminal).close()
    assert terminal.closed


def test_graph_from_plain_strings_is_linear():
    planner = _planner(terminal=StubTerminal())
    graph = planner._graph_from_plan(["a", "b", "c"])
    graph.validate()
    assert graph.get_node("s2").depends_on == ["s1"]
    assert graph.get_node("s3").depends_on == ["s2"]


def test_run_records_to_recorder_when_supplied():
    class Recorder:
        def __init__(self):
            self.started = []
            self.actions = []
            self.finished = []

        def start_task(self, desc, agent="browser", user_id=None, chat_id=None):
            self.started.append(desc)
            return 7

        def log_action(self, task_id, action, agent_type=None, status=None, error=None):
            self.actions.append((task_id, action))

        def finish_task(self, task_id, status, summary):
            self.finished.append((task_id, status))

    recorder = Recorder()
    planner = Planner(
        executor=StubBrowser(), model=None, os_executor=None, recorder=recorder
    )
    result = planner.run("open example.com")

    assert result["status"] == "success"
    assert recorder.started == ["open example.com"]
    assert recorder.actions  # one action logged per node
    assert recorder.finished == [(7, "success")]


# ---------------------------------------------------------------------------
# MCP routes through the Planner (no second execution path)
# ---------------------------------------------------------------------------


def test_mcp_adapter_delegates_to_planner():
    from major_browser_agent.mcp import AtlasMCPAdapter

    class RecordingPlanner:
        def __init__(self):
            self.calls = []

        def run(self, task, max_iterations=None, approval_handler=None, plan=None):
            self.calls.append((task, plan))
            return {"status": "success", "summary": "ok"}

    adapter = AtlasMCPAdapter(core=StubBrowser())
    recorder = RecordingPlanner()
    adapter._planner = recorder
    adapter._session = None
    adapter._core = None  # force delegation to the injected recorder

    result = adapter.run_task("do the thing")

    assert result["status"] == "success"
    assert recorder.calls == [("do the thing", None)]


def test_mcp_adapter_builds_planner_for_injected_core():
    from major_browser_agent.mcp import AtlasMCPAdapter

    adapter = AtlasMCPAdapter(core=StubBrowser())
    planner = adapter._get_planner()
    assert isinstance(planner, Planner)
    assert planner._executor is adapter._core