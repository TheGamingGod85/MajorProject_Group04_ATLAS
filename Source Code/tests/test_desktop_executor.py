"""The desktop executor's tool layer: observation, capability and gating.

A fake client stands in for the driver, so these run without a desktop. Each
test pins a refusal the model must be able to act on, or a verification verdict
that stops "I clicked it" from being reported as success.
"""

from __future__ import annotations

from contextlib import contextmanager

import pytest

from major_browser_agent import events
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
KDE_WAYLAND = DesktopProfile(
    platform="linux",
    session_type="wayland",
    desktop="kde",
    native_wayland=True,
    available=True,
    semantic_background=True,
    raw_background=False,
    activation=False,
    reason="KDE/KWin Wayland: helper is read-only.",
)
HEADLESS = DesktopProfile(
    platform="linux",
    session_type="headless",
    available=False,
    reason="no DISPLAY or WAYLAND_DISPLAY — this is a headless session",
)


def _state(snapshot: str, label: str = "Save") -> dict:
    return {
        "tool": "get_window_state",
        "text": "window state",
        "structured": {
            "snapshot_id": snapshot,
            "pid": 1,
            "window_id": 10,
            "elements": [
                {
                    "element_token": f"{snapshot}:1",
                    "role": "button",
                    "label": label,
                    "depth": 0,
                }
            ],
            "elements_complete": True,
        },
        "images": [],
        "is_error": False,
    }


class FakeClient:
    """Records every driver call and answers from canned results."""

    def __init__(self, state=None, action=None):
        self.calls: list[tuple[str, dict]] = []
        self.state = state or (lambda n: _state(f"s{n:08x}"))
        self.action = action or {
            "effect": "confirmed",
            "route": "uia",
        }
        self.started = 0
        self.stopped = 0
        self.running = False

    def start(self):
        self.started += 1
        self.running = True

    def stop(self):
        self.stopped += 1
        self.running = False

    def tools(self):
        return []

    def call(self, name, args=None):
        self.calls.append((name, dict(args or {})))
        if name == "get_window_state":
            seen = sum(1 for call, _ in self.calls if call == "get_window_state")
            return self.state(seen)
        if name == "list_windows":
            return {
                "tool": name,
                "text": "windows",
                "structured": {
                    "windows": [
                        {"pid": 1, "window_id": 10, "title": "Editor"},
                    ]
                },
                "images": [],
                "is_error": False,
            }
        return {
            "tool": name,
            "text": f"{name} done",
            "structured": dict(self.action),
            "images": [],
            "is_error": False,
        }


def _make(profile=WINDOWS, client=None, approver=None) -> DesktopExecutor:
    return DesktopExecutor(
        model=None,
        client=client or FakeClient(),
        approver=approver,
        profile=profile,
    )


def _tool(executor: DesktopExecutor, name: str):
    return {t.name: t for t in executor._tools}[name]


def _observe(executor: DesktopExecutor, pid: int = 1, window_id: int = 10) -> str:
    return _tool(executor, "get_window_state").invoke(
        {"pid": pid, "window_id": window_id, "include_screenshot": False}
    )


@contextmanager
def _decide(answer: str):
    previous = events.get_decision_approver()
    events.set_decision_approver(lambda *a, **k: answer)
    try:
        yield
    finally:
        events.set_decision_approver(previous)


@pytest.fixture
def decisions():
    """Install a decision approver; returns the list of scopes it was asked."""

    class Recorder:
        def __init__(self):
            self.scopes: list[str] = []
            self.answer = "once"

        def __call__(self, action, detail, **meta):
            self.scopes.append(meta.get("scope", ""))
            return self.answer

    recorder = Recorder()
    previous = events.get_decision_approver()
    events.set_decision_approver(recorder)
    yield recorder
    events.set_decision_approver(previous)


def test_an_action_on_an_unread_window_is_refused():
    client = FakeClient()
    executor = _make(client=client)
    with _decide("once"):
        out = _tool(executor, "click").invoke(
            {"pid": 1, "window_id": 10, "element_token": "s00000001:1"}
        )
    assert "OBSERVE FIRST" in out
    assert client.calls == []


def test_a_token_from_an_older_snapshot_is_refused():
    client = FakeClient()
    executor = _make(client=client)
    _observe(executor)
    _observe(executor)  # newer snapshot invalidates the first token
    with _decide("once"):
        out = _tool(executor, "click").invoke(
            {"pid": 1, "window_id": 10, "element_token": "s00000001:1"}
        )
    assert "STALE element_token" in out
    assert [name for name, _ in client.calls] == ["get_window_state"] * 2


def test_a_confirmed_effect_is_reported_as_verified(decisions):
    client = FakeClient()
    executor = _make(client=client)
    _observe(executor)
    token = "s00000001:1"
    out = _tool(executor, "click").invoke(
        {"pid": 1, "window_id": 10, "element_token": token}
    )
    assert "Verified" in out
    assert decisions.scopes == ["desktop:1:10"]
    assert [name for name, _ in client.calls][-1] == "click"


def test_an_unconfirmed_action_that_changed_nothing_says_so(decisions):
    # Same tree every read, so the re-read after the action proves no change.
    client = FakeClient(action={"effect": "unverifiable"})
    executor = _make(client=client)
    _observe(executor)
    out = _tool(executor, "click").invoke(
        {"pid": 1, "window_id": 10, "element_token": "s00000001:1"}
    )
    assert "did NOT change" in out
    assert "effect=unverifiable" in out


def test_a_blocked_action_never_reaches_the_driver(decisions):
    decisions.answer = "block"
    client = FakeClient()
    executor = _make(client=client)
    _observe(executor)
    out = _tool(executor, "click").invoke(
        {"pid": 1, "window_id": 10, "element_token": "s00000001:1"}
    )
    assert "BLOCKED by the user" in out
    assert "do not retry" in out
    assert [name for name, _ in client.calls] == ["get_window_state"]


def test_background_unavailable_asks_for_a_foreground_retry(decisions):
    client = FakeClient(
        action={"code": "background_unavailable", "hint": "use foreground"}
    )
    executor = _make(client=client)
    _observe(executor)
    out = _tool(executor, "click").invoke(
        {"pid": 1, "window_id": 10, "element_token": "s00000001:1"}
    )
    assert "Background delivery is unavailable" in out
    assert "foreground=true" in out


def test_kde_wayland_refuses_raw_background_input_and_activation(decisions):
    client = FakeClient()
    executor = _make(profile=KDE_WAYLAND, client=client)
    _observe(executor)
    raw = _tool(executor, "click").invoke({"pid": 1, "window_id": 10, "x": 5, "y": 5})
    front = _tool(executor, "bring_to_front").invoke({"pid": 1, "window_id": 10})
    assert "REFUSED (platform limit)" in raw
    assert "REFUSED (platform limit)" in front
    assert [name for name, _ in client.calls] == ["get_window_state"]

    # The semantic route still works there.
    semantic = _tool(executor, "click").invoke(
        {"pid": 1, "window_id": 10, "element_token": "s00000001:1", "foreground": True}
    )
    assert "REFUSED" in semantic, "foreground must be refused on KDE Wayland"


def test_a_chat_grant_covers_the_app_not_every_app(decisions):
    decisions.answer = "chat"
    client = FakeClient()
    executor = _make(client=client)
    _observe(executor, pid=1, window_id=10)
    _observe(executor, pid=2, window_id=20)
    click = _tool(executor, "click")

    first = click.invoke(
        {"pid": 1, "window_id": 10, "element_token": "s00000001:1"}
    )
    assert "Verified" in first
    assert len(decisions.scopes) == 1

    # Same app, different window: the grant still covers it.
    _observe(executor, pid=1, window_id=10)
    second = click.invoke(
        {"pid": 1, "window_id": 10, "element_token": "s00000003:1"}
    )
    assert "Verified" in second
    assert len(decisions.scopes) == 1

    decisions.answer = "block"
    other_app = click.invoke(
        {"pid": 2, "window_id": 20, "element_token": "s00000002:1"}
    )
    assert "BLOCKED" in other_app
    assert len(decisions.scopes) == 2
    assert decisions.scopes[-1] == "desktop:2:20"


def test_a_headless_session_fails_before_starting_the_driver():
    client = FakeClient()
    executor = _make(profile=HEADLESS, client=client)
    result = executor.run_task("open the settings dialog")
    assert result["status"] == "failed"
    assert "headless" in result["summary"]
    assert client.started == 0


def test_launch_and_kill_are_gated_with_their_own_risk(decisions):
    client = FakeClient()
    executor = _make(client=client)
    _tool(executor, "launch_app").invoke({"name": "Text Editor"})
    _tool(executor, "kill_app").invoke({"pid": 99})
    assert len(decisions.scopes) == 2
    assert [name for name, _ in client.calls] == ["launch_app", "kill_app"]
