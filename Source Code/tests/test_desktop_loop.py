"""The desktop loop: observe → act → verify → recover, across several windows.

Each test pins one behaviour the earlier build lacked: click coordinates in the
same space as the rendered tree, a blank-area click refused instead of silently
clicking window background, a window list that notices the user switching apps,
new windows, closed windows and slow app startup, and a recovery budget that
stops a task instead of letting the model repeat a no-op.
"""

from __future__ import annotations

from contextlib import contextmanager

import pytest

from major_browser_agent import events
from major_browser_agent.desktop import executor as executor_module
from major_browser_agent.desktop.executor import DesktopExecutor
from major_browser_agent.desktop.profile import DesktopProfile

WINDOWS = DesktopProfile(
    platform="windows",
    session_type="native",
    available=True,
    semantic_background=True,
    raw_background=True,
    activation=True,
)


def _el(token, label="Save", frame=(120, 80, 90, 30), actions=("invoke",), **extra):
    element = {
        "element_token": token,
        "role": extra.pop("role", "Button"),
        "label": label,
        "depth": 0,
        "actions": list(actions),
        "frame": {"x": frame[0], "y": frame[1], "w": frame[2], "h": frame[3]},
    }
    element.update(extra)
    return element


def _state(
    snapshot="s00000001",
    *,
    bounds=(100, 50, 800, 600),
    screenshot=(800, 600),
    elements=None,
):
    return {
        "tool": "get_window_state",
        "text": "window state",
        "structured": {
            "snapshot_id": snapshot,
            "elements": elements if elements is not None else [_el(f"{snapshot}:0")],
            "elements_complete": True,
            "window_bounds": {
                "x": bounds[0],
                "y": bounds[1],
                "width": bounds[2],
                "height": bounds[3],
            },
            "screenshot_width": screenshot[0],
            "screenshot_height": screenshot[1],
        },
        "images": [],
        "is_error": False,
    }


def _row(
    pid,
    window_id,
    title="Editor",
    *,
    x=0,
    y=0,
    w=800,
    h=600,
    z=0,
    minimized=False,
    app="",
):
    return {
        "pid": pid,
        "window_id": window_id,
        "title": title,
        "app_name": app,
        "bounds": {"x": x, "y": y, "width": w, "height": h},
        "z_index": z,
        "is_on_screen": True,
        "minimized": minimized,
    }


class Scripted:
    """A driver stand-in whose answers are functions of the call history."""

    def __init__(self, *, windows=None, state=None, action=None):
        self.calls: list[tuple[str, dict]] = []
        self.started = 0
        self.stopped = 0
        self._windows = windows or (lambda n, args: [_row(1, 10)])
        self._state = state or (
            lambda n, pid, wid: _state(f"s{n:08x}", elements=[_el(f"s{n:08x}:0")])
        )
        self._action = action or (lambda n, name, args: {"effect": "confirmed"})

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1

    def tools(self):
        return []

    def call(self, name, args=None):
        args = dict(args or {})
        self.calls.append((name, args))
        n = sum(1 for call, _ in self.calls if call == name)
        if name == "list_windows":
            return {
                "tool": name,
                "text": "windows",
                "structured": {"windows": self._windows(n, args)},
                "images": [],
                "is_error": False,
            }
        if name == "get_window_state":
            return self._state(
                n, int(args.get("pid") or 0), int(args.get("window_id") or 0)
            )
        structured = self._action(n, name, args)
        if isinstance(structured, tuple):
            structured, images = structured
            return {
                "tool": name,
                "text": f"{name} done",
                "structured": structured,
                "images": images,
                "is_error": False,
            }
        return {
            "tool": name,
            "text": f"{name} done",
            "structured": dict(structured),
            "images": [],
            "is_error": False,
        }


def _make(client, *, model=None) -> DesktopExecutor:
    return DesktopExecutor(
        model=model,
        client=client,
        approver=lambda *a, **k: True,
        profile=WINDOWS,
    )


def _tool(executor: DesktopExecutor, name: str):
    return {t.name: t for t in executor._tools}[name]


def _observe(executor: DesktopExecutor, pid: int = 1, window_id: int = 10) -> str:
    return _tool(executor, "get_window_state").invoke(
        {"pid": pid, "window_id": window_id, "include_screenshot": False}
    )


def _token(executor: DesktopExecutor, pid: int = 1, window_id: int = 10) -> str:
    return next(iter(executor._contexts[(pid, window_id)].tokens))


def _click(executor: DesktopExecutor, **kwargs) -> str:
    return _tool(executor, "click").invoke({"pid": 1, "window_id": 10, **kwargs})


@contextmanager
def _decide(answer: str):
    previous = events.get_decision_approver()
    events.set_decision_approver(lambda *a, **k: answer)
    try:
        yield
    finally:
        events.set_decision_approver(previous)


@pytest.fixture(autouse=True)
def approved():
    with _decide("once"):
        yield


# -- coordinates ---------------------------------------------------------


def test_frames_are_rendered_as_window_local_click_points():
    """Screen coordinates from UIA, click pixels for the model, one space."""
    client = Scripted(
        state=lambda n, pid, wid: _state(
            f"s{n:08x}",
            bounds=(100, 50, 800, 600),
            screenshot=(800, 600),
            elements=[_el(f"s{n:08x}:0", frame=(120, 80, 90, 30))],
        )
    )
    out = _observe(_make(client))
    assert "@ click 20,30 90x30" in out
    assert "window-local screenshot pixels" in out
    assert "@ screen" not in out


def test_a_scaled_screenshot_converts_frames_correctly():
    client = Scripted(
        state=lambda n, pid, wid: _state(
            f"s{n:08x}",
            bounds=(1366, 0, 1366, 720),
            screenshot=(683, 360),
            elements=[_el(f"s{n:08x}:0", frame=(2595, 0, 45, 43))],
        )
    )
    out = _observe(_make(client))
    # (2595-1366)*0.5, (0-0)*0.5, 45*0.5, 43*0.5
    assert "@ click 614,0 22x22" in out


def test_passing_screen_coordinates_as_a_click_point_is_refused():
    """The blank-area root cause: 2595 is not a point in a 1366-wide window."""
    client = Scripted(
        state=lambda n, pid, wid: _state(
            f"s{n:08x}",
            bounds=(1366, 0, 1366, 720),
            screenshot=(1366, 720),
            elements=[_el(f"s{n:08x}:0", frame=(2595, 0, 45, 43))],
        )
    )
    executor = _make(client)
    _observe(executor)
    out = _click(executor, x=2595, y=0)
    assert "OUTSIDE WINDOW" in out
    assert "window-local screenshot pixels" in out
    assert [name for name, _ in client.calls][-1] == "get_window_state"


def test_a_point_on_window_background_is_refused_with_nearest_tokens():
    client = Scripted()
    executor = _make(client)
    _observe(executor)
    out = _click(executor, x=400, y=400)
    assert "BLANK AREA" in out
    assert "s00000001:0" in out, "the refusal must offer a usable token"
    assert "at 65,45" in out, "nearest coordinates must be clickable pixels"
    assert [name for name, _ in client.calls] == ["get_window_state"]


def test_a_canvas_window_without_actionable_elements_still_takes_points():
    client = Scripted(
        state=lambda n, pid, wid: _state(
            f"s{n:08x}", elements=[_el(f"s{n:08x}:0", actions=())]
        )
    )
    executor = _make(client)
    _observe(executor)
    out = _click(executor, x=400, y=400)
    assert "Verified" in out, "a canvas click is the only route; verify, don't refuse"


def test_frames_from_outside_the_window_are_not_offered_as_click_points():
    """A helper window can report 16x16 bounds plus its owner's 1366-wide tree."""
    client = Scripted(
        state=lambda n, pid, wid: _state(
            f"s{n:08x}",
            bounds=(0, 0, 16, 16),
            screenshot=(16, 16),
            elements=[_el(f"s{n:08x}:0", frame=(1366, 0, 45, 43))],
        )
    )
    executor = _make(client)
    out = _observe(executor)
    assert "@ click" not in out
    assert "outside this window" in out
    assert "use the element_token" in out
    # With no point in the window worth offering, a point click is not
    # refused as blank area — the token is the route and verify still grades.
    assert "Verified" in _click(executor, x=8, y=8)


# -- windows -------------------------------------------------------------


def test_observing_a_second_window_keeps_the_first_window_usable():
    client = Scripted(
        windows=lambda n, args: [_row(1, 10, "Editor"), _row(2, 20, "Browser")]
    )

    def state(n, pid, wid):
        return _state(f"s{n:08x}", elements=[_el(f"s{n:08x}:0")])

    client._state = state
    executor = _make(client)
    _observe(executor, 1, 10)
    _observe(executor, 2, 20)
    out = _click(executor, element_token="s00000001:0")
    assert "Verified" in out, "window 1's snapshot is still the current one"


def test_switching_the_target_keeps_per_window_contexts():
    client = Scripted(
        windows=lambda n, args: [_row(1, 10, "Editor"), _row(2, 20, "Browser")]
    )
    executor = _make(client)
    _observe(executor, 1, 10)
    _tool(executor, "set_target").invoke({"pid": 2, "window_id": 20})
    _observe(executor, 2, 20)
    assert executor._target == (2, 20)
    assert set(executor._contexts) == {(1, 10), (2, 20)}

    out = _click(executor, pid=2, window_id=20, element_token="s00000002:0")
    assert "Verified" in out
    assert executor._target == (2, 20)


def test_the_user_switching_apps_is_reported_and_the_target_survives():
    def windows(n, args):
        if n == 1:  # first sync: the agent's window is in front
            return [_row(1, 10, "Editor", z=0), _row(2, 20, "Terminal", z=5)]
        return [_row(1, 10, "Editor", z=5), _row(2, 20, "Terminal", z=0)]

    executor = _make(Scripted(windows=windows))
    _observe(executor)
    _tool(executor, "list_windows").invoke({})  # baseline: target in front
    out = _click(executor, element_token="s00000001:0")
    assert "FOCUS CHANGED by the user" in out
    assert "Terminal" in out
    assert "still open" in out, "the user must be told where the task continues"
    assert executor._target == (1, 10)
    assert executor._user_focus_changes == 1


def test_a_foreground_window_that_is_not_the_target_is_reported_up_front():
    executor = _make(
        Scripted(
            windows=lambda n, args: [
                _row(1, 10, "Editor", z=5),
                _row(2, 20, "Terminal", z=0),
            ]
        )
    )
    _observe(executor)
    out = _tool(executor, "list_windows").invoke({})
    assert "USER FOCUS ELSEWHERE" in out
    assert "Terminal" in out
    assert "not your target" in out
    assert executor._user_focus_changes == 0, "a baseline is not a change"


def test_a_new_dialog_is_announced_as_unexpected():
    def windows(n, args):
        rows = [_row(1, 10, "Editor", z=0)]
        if n >= 2:
            rows.append(_row(1, 11, "Save changes?", z=1))
        return rows

    executor = _make(Scripted(windows=windows))
    list_windows = _tool(executor, "list_windows")
    list_windows.invoke({})  # baseline
    out = list_windows.invoke({})
    assert "UNEXPECTED DIALOG" in out
    assert "Save changes?" in out
    assert "inspect" in out.lower()
    assert "baseline" not in out, "the first sync must not announce its own windows"


def test_a_closed_target_window_is_refused_without_touching_the_driver():
    def windows(n, args):
        return [_row(1, 10)] if n == 1 else []

    client = Scripted(windows=windows)
    executor = _make(client)
    _observe(executor)
    _tool(executor, "list_windows").invoke({})  # baseline still has the target
    out = _click(executor, element_token="s00000001:0")
    assert "TARGET WINDOW CLOSED" in out
    assert "WINDOW GONE" in out
    assert [name for name, _ in client.calls] == [
        "get_window_state",
        "list_windows",
        "list_windows",
    ]


def test_a_pid_filtered_window_list_does_not_forget_other_windows():
    client = Scripted(
        windows=lambda n, args: [_row(1, 10, "Editor"), _row(2, 20, "Browser")]
    )
    executor = _make(client)
    _tool(executor, "list_windows").invoke({})
    _tool(executor, "list_windows").invoke({"pid": 2})
    assert set(executor._registry._windows) == {(1, 10), (2, 20)}


def test_a_slow_starting_app_is_waited_for(monkeypatch):
    monkeypatch.setattr(executor_module, "LAUNCH_WAIT", 1.0)
    monkeypatch.setattr(executor_module, "LAUNCH_POLL", 0.01)
    client = Scripted(
        windows=lambda n, args: [] if n < 3 else [_row(99, 770, "Untitled - Notepad")],
        action=lambda n, name, args: (
            {"pid": 99, "windows": []}
            if name == "launch_app"
            else {"effect": "confirmed"}
        ),
    )
    executor = _make(client)
    out = _tool(executor, "launch_app").invoke({"name": "Notepad"})
    assert "Window ready after" in out
    assert "Notepad" in out
    assert executor._target == (99, 770)


def test_an_app_that_never_opens_a_window_is_not_called_a_failure(monkeypatch):
    monkeypatch.setattr(executor_module, "LAUNCH_WAIT", 0.05)
    monkeypatch.setattr(executor_module, "LAUNCH_POLL", 0.01)
    client = Scripted(
        windows=lambda n, args: [],
        action=lambda n, name, args: {"pid": 99} if name == "launch_app" else {},
    )
    out = _tool(_make(client), "launch_app").invoke({"name": "Slow App"})
    assert "No window for 'Slow App'" in out
    assert "list_windows later" in out


# -- failure and recovery ------------------------------------------------


def test_a_noop_action_is_a_failure_not_a_success():
    client = Scripted(action=lambda n, name, args: {"effect": "unverifiable"})
    executor = _make(client)
    _observe(executor)
    out = _click(executor, element_token="s00000001:0")
    assert "did NOT change" in out
    assert "RECOVERY:" in out
    assert "1/3" in out


def test_repeating_a_failed_action_is_refused():
    client = Scripted(action=lambda n, name, args: {"effect": "unverifiable"})
    executor = _make(client)
    _observe(executor)
    coords = {"x": 65, "y": 45}
    first = _click(executor, **coords)
    assert "did NOT change" in first
    second = _click(executor, **coords)
    assert "REPEAT REFUSED" in second
    clicks = [n for n, _ in client.calls if n == "click"]
    assert clicks == ["click"], "the identical call must not reach the driver twice"


def test_the_recovery_budget_stops_the_run():
    client = Scripted(action=lambda n, name, args: {"effect": "unverifiable"})
    executor = _make(client)
    _observe(executor)
    _click(executor, x=65, y=45)
    _click(executor, x=65, y=45)
    third = _click(executor, x=65, y=45)
    assert "RECOVERY EXHAUSTED" in third
    assert executor._abort
    assert [n for n, _ in client.calls].count("click") == 1


def test_a_successful_action_after_a_failure_clears_the_budget():
    def action(n, name, args):
        if name != "click":
            return {"effect": "confirmed"}
        return {"effect": "confirmed"} if n >= 2 else {"effect": "unverifiable"}

    client = Scripted(action=action)
    executor = _make(client)
    _observe(executor)
    failed = _click(executor, element_token=_token(executor))
    assert "RECOVERY:" in failed
    _observe(executor)
    recovered = _click(executor, element_token=_token(executor))
    assert "Verified" in recovered
    assert executor._failures == 0
    assert executor._failed_calls == {}


# -- vision --------------------------------------------------------------


def test_a_screenshot_is_attached_to_the_model_read(monkeypatch):
    monkeypatch.setenv("ATLAS_DESKTOP_VISION", "1")
    png = "iVBORw0KGgoAAAANSUhEUg=="

    def state(n, pid, wid):
        base = _state(f"s{n:08x}")
        base["structured"]["images"] = [{"mime_type": "image/png", "data_base64": png}]
        return base

    executor = _make(Scripted(state=state))
    out = _observe(executor)
    content = executor._tool_content("get_window_state", out)
    assert isinstance(content, list)
    assert content[1]["image_url"]["url"] == f"data:image/png;base64,{png}"


def test_a_screenshot_is_not_attached_when_the_model_cannot_see(monkeypatch):
    monkeypatch.setenv("ATLAS_DESKTOP_VISION", "0")

    def state(n, pid, wid):
        base = _state(f"s{n:08x}")
        base["structured"]["images"] = [
            {"mime_type": "image/png", "data_base64": "AAAA"}
        ]
        return base

    executor = _make(Scripted(state=state))
    out = _observe(executor)
    assert executor._tool_content("get_window_state", out) == out


def test_a_text_only_read_does_not_reuse_an_older_screenshot(monkeypatch):
    monkeypatch.setenv("ATLAS_DESKTOP_VISION", "1")

    def state(n, pid, wid):
        base = _state(f"s{n:08x}")
        if n == 1:
            base["structured"]["images"] = [
                {"mime_type": "image/png", "data_base64": "AAAA"}
            ]
        return base

    executor = _make(Scripted(state=state))
    _observe(executor)
    _tool(executor, "get_window_state").invoke(
        {"pid": 1, "window_id": 10, "include_screenshot": False}
    )
    assert executor._last_image is None
    assert isinstance(executor._tool_content("click", "done"), str)
