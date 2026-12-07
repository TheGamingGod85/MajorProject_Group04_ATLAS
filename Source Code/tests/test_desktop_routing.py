"""The desktop backend is reachable from the app, the plan and the MCP tool.

The executor existing is not enough: it has to be registered, routed, gated and
torn down like the other two backends.
"""

from __future__ import annotations

import inspect

from major_browser_agent.planner import Planner


class FakeDesktop:
    def __init__(self):
        self.tasks: list[str] = []
        self._approver = "original"
        self.closed = False
        self.grants_cleared = 0
        self.seen_handler = []

    def run_task(self, task, max_iterations=10):
        self.tasks.append(task)
        self.seen_handler.append(self._approver)
        return {"status": "success", "summary": f"did {task}", "milestones": []}

    def close(self):
        self.closed = True

    def clear_grants(self):
        self.grants_cleared += 1


def _planner(desktop=None):
    return Planner(executor=None, model=None, desktop_executor=desktop)


def test_a_desktop_backend_is_registered():
    planner = _planner(FakeDesktop())
    assert "desktop" in planner._backends


def test_an_explicit_desktop_step_runs_on_the_desktop_backend():
    desktop = FakeDesktop()
    planner = _planner(desktop)
    handler = lambda *a, **k: "once"  # noqa: E731

    result = planner.run(
        "open settings",
        plan=[{"task": "click Save in Settings", "agent": "desktop"}],
        approval_handler=handler,
    )

    assert desktop.tasks == ["click Save in Settings"]
    assert result["status"] == "success"
    assert desktop.seen_handler == [handler]
    assert desktop._approver == "original", "the per-run handler must be restored"


def test_a_string_plan_can_map_to_desktop_by_name():
    graph = _planner(FakeDesktop())._graph_from_plan(
        [{"task": "click Save", "agent": "desktop", "depends_on": []}]
    )
    assert [node.backend for node in graph.nodes] == ["desktop"]


def test_without_a_desktop_backend_the_step_says_so_clearly():
    planner = _planner(None)
    tool = planner._tool_map["run_desktop_task"]
    out = tool.invoke({"task": "click Save"})
    assert "unavailable" in out.lower()
    assert "Desktop-Executor" in out


def test_close_closes_the_desktop_executor():
    desktop = FakeDesktop()
    _planner(desktop).close()
    assert desktop.closed


def test_the_session_builds_and_passes_a_desktop_executor():
    from major_browser_agent import main

    source = inspect.getsource(main.Session._ensure_planner)
    assert "_build_desktop_executor_static" in source
    assert "desktop_executor=desktop_exec" in source


def test_a_failing_desktop_builder_does_not_take_the_session_down(monkeypatch):
    from major_browser_agent import main

    class Broken:
        def __init__(self, model, **kwargs):
            raise RuntimeError("cua-driver missing")

    monkeypatch.setattr(main, "DesktopExecutor", Broken)
    assert main.Session._build_desktop_executor_static("the-model") is None


def test_a_new_chat_clears_desktop_grants():
    from major_browser_agent import main

    class FakePlanner:
        _chat_id = None
        _os_executor = None
        _desktop_executor = None

    desktops = FakeDesktop()
    session = main.Session({})
    session._planner = FakePlanner()
    session._planner._desktop_executor = desktops
    session.set_chat(1)
    assert desktops.grants_cleared == 1
    session.set_chat(1)  # unchanged chat: approvals survive
    assert desktops.grants_cleared == 1
    session.set_chat(2)
    assert desktops.grants_cleared == 2


def test_a_new_chat_clears_browser_grants_through_the_core():
    """A scheduled run opens a fresh chat while the Planner is alive.

    `Session.set_chat` used to call `clear_grants()` on the Planner's `_executor`,
    which is the `AtlasCore` wrapper, not the browser `Executor` — so a scheduled
    run raised AttributeError before its first step, killed the bridge's only
    worker thread and left the app swallowing every later message.
    """
    from major_browser_agent import main
    from major_browser_agent.core.runtime import AtlasCore

    class FakeBrowser:
        def __init__(self):
            self.cleared = 0

        def clear_grants(self):
            self.cleared += 1

    browser = FakeBrowser()
    core = AtlasCore(executor=browser)

    class FakePlanner:
        _chat_id = None
        _os_executor = None
        _desktop_executor = None
        _executor = core

    session = main.Session({})
    session._planner = FakePlanner()
    session.set_chat(9)
    assert browser.cleared == 1


def test_mcp_desktop_environment_pins_the_desktop_backend():
    from major_browser_agent.mcp.adapter import AtlasMCPAdapter

    calls = {}

    class FakePlanner:
        def run(self, task, **kwargs):
            calls.update(kwargs, task=task)
            return {"status": "success", "summary": "ok"}

    adapter = AtlasMCPAdapter(planner=FakePlanner())
    adapter.run_task("click Save", environment="desktop")
    assert calls["plan"] == [{"task": "click Save", "agent": "desktop"}]

    adapter.run_task("open the site", environment="browser")
    assert calls["plan"] is None
