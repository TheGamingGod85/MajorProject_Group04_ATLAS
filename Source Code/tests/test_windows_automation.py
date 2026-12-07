"""Tests for Windows Automation (CUA tree-first, vision gate, safe controls, routing, verifier)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from major_browser_agent import events, settings_store
from major_browser_agent.computers.windows_automation import (
    WindowsAutomationComputer,
    system_controls,
)
from major_browser_agent.core import (
    ApprovalPolicy,
    AtlasCore,
    TaskOptions,
    WindowsAutomationVerifier,
)
from major_browser_agent.executor import Executor
from major_browser_agent.planner import Planner
from major_browser_agent.understanding import understand


# ---------------------------------------------------------------------------
# Helpers / Fakes
# ---------------------------------------------------------------------------


class _FakeBridge:
    def __init__(self):
        self.started = False
        self.closed = False
        self.auth_callback = None
        self.windows = [
            {
                "window_id": 101,
                "pid": 1001,
                "app_name": "notepad.exe",
                "title": "Untitled - Notepad",
                "x": 0.0,
                "y": 0.0,
                "width": 800.0,
                "height": 600.0,
                "minimized": False,
                "is_on_screen": True,
            },
            {
                "window_id": 202,
                "pid": 2002,
                "app_name": "chrome.exe",
                "title": "Google Chrome",
                "x": 800.0,
                "y": 0.0,
                "width": 800.0,
                "height": 600.0,
                "minimized": False,
                "is_on_screen": True,
            },
        ]
        self.apps = [
            {
                "name": "Notepad",
                "pid": 1001,
                "running": True,
                "bundle_id": "notepad.exe",
                "launch_path": "notepad.exe",
                "kind": "desktop",
            }
        ]
        self.window_state_calls: list[dict] = []
        self.clicked_tokens: list[str] = []
        self.clicked_coords: list[tuple[float, float]] = []
        self.frame_calls: list[tuple[int, float, float, float, float]] = []

    def set_auth_callback(self, cb):
        self.auth_callback = cb

    def start(self):
        self.started = True

    def close(self):
        self.closed = True

    def list_windows(self, on_screen_only: bool = True):
        return list(self.windows)

    def list_apps(self):
        return list(self.apps)

    def get_screen_size(self):
        return (1920, 1080)

    def get_window_state(
        self,
        pid: int,
        window_id: int,
        *,
        include_tree: bool = True,
        include_screenshot: bool = False,
        since=None,
        max_elements: int = 120,
        max_depth: int = 8,
    ):
        self.window_state_calls.append(
            {
                "pid": pid,
                "window_id": window_id,
                "include_tree": include_tree,
                "include_screenshot": include_screenshot,
            }
        )
        elements = [
            SimpleNamespace(
                element_index=0,
                role="button",
                label="File",
                value=None,
                is_password=False,
                enabled=True,
                actions=["press"],
                element_token="tok-file",
                frame=SimpleNamespace(x=10.0, y=10.0, width=40.0, height=20.0),
            ),
            SimpleNamespace(
                element_index=1,
                role="text_field",
                label="API Key",
                value="super-secret-value",
                is_password=True,
                enabled=True,
                actions=["type"],
                element_token="tok-pwd",
                frame=SimpleNamespace(x=10.0, y=50.0, width=200.0, height=24.0),
            ),
        ]
        images = (
            [SimpleNamespace(data=b"\x89PNG\r\n\x1a\nFAKEPNG", base64=None)]
            if include_screenshot
            else []
        )
        return SimpleNamespace(
            snapshot_id="snap-1",
            elements=elements,
            degraded=False,
            degraded_reason=None,
            tree_markdown="",
            images=images,
        )

    def get_desktop_state(self, max_image_dimension: int = 1280):
        return SimpleNamespace(
            images=[SimpleNamespace(data=b"\x89PNG\r\n\x1a\nDESKPNG", base64=None)]
        )

    def click_element(self, pid: int, window_id: int, element_token: str):
        self.clicked_tokens.append(element_token)

    def click_at(self, x: float, y: float, **kwargs):
        self.clicked_coords.append((x, y))

    def set_window_frame(
        self, pid: int, window_id: int, x: float, y: float, width: float, height: float
    ):
        self.frame_calls.append((window_id, x, y, width, height))
        for w in self.windows:
            if w["window_id"] == window_id:
                w["x"], w["y"], w["width"], w["height"] = x, y, width, height


class _ScriptedModel:
    """Fake BaseChatModel returning scripted AIMessage tool-call sequences."""

    def __init__(self, responses: list[AIMessage]):
        self._responses = list(responses)
        self.seen_messages: list[list] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen_messages.append(list(messages))
        return self._responses.pop(0)


# ---------------------------------------------------------------------------
# 1. Routing tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "split screen Chrome and Notepad",
        "swap the split windows",
        "set volume to 35",
        "mute the speakers",
        "reduce brightness to 50",
        "check cpu usage and battery",
        "open task manager to see system usage",
        "take a screenshot",
        "open notepad",
        "open lm studio",
    ],
)
def test_windows_tasks_route_to_windows_automation(text):
    assert understand(text).kind == "windows_automation"


def test_mixed_browser_and_windows_task_routes_separately():
    u = understand("open youtube.com then split screen Chrome and Notepad")
    assert u.kind == "mixed"
    assert u.step_agents == ["browser", "windows_automation"]


# ---------------------------------------------------------------------------
# 2. Accessibility-tree-first & hardcore vision lock
# ---------------------------------------------------------------------------


def test_tree_first_sends_zero_images_and_redacts_passwords():
    bridge = _FakeBridge()
    comp = WindowsAutomationComputer(bridge=bridge)
    model = _ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "click_ref", "args": {"ref": "L0"}}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "2",
                        "name": "task_complete",
                        "args": {"summary": "Clicked File."},
                    }
                ],
            ),
        ]
    )
    exe = Executor(
        computer=comp,
        model=model,
        vision_mode="tree_first",
        vision_permission_provider=lambda: "ask",
    )
    prev = events.get_approver()
    events.set_approver(lambda a, d: True)
    try:
        res = exe.run_task("Click File in Notepad")
    finally:
        events.set_approver(prev)

    assert res["status"] == "success"
    assert bridge.clicked_tokens == ["tok-file"]
    # Every get_window_state call had include_screenshot=False
    assert all(c["include_screenshot"] is False for c in bridge.window_state_calls)
    # No image_url was ever sent to the model
    first_human = model.seen_messages[0][1]
    assert isinstance(first_human.content, str)
    assert "super-secret-value" not in first_human.content
    assert "[REDACTED PASSWORD]" in first_human.content
    for batch in model.seen_messages:
        for msg in batch:
            if isinstance(msg, HumanMessage) and isinstance(msg.content, list):
                assert not any(
                    item.get("type") == "image_url" for item in msg.content
                )


def test_pixel_tools_are_hard_blocked_until_vision_approved():
    bridge = _FakeBridge()
    comp = WindowsAutomationComputer(bridge=bridge)
    model = _ScriptedModel(
        [
            # Model tries to cheat with click_at before asking permission
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "1", "name": "click_at", "args": {"x": 500, "y": 500}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "2",
                        "name": "task_complete",
                        "args": {"summary": "Done without pixels."},
                    }
                ],
            ),
        ]
    )
    exe = Executor(
        computer=comp,
        model=model,
        vision_mode="tree_first",
        vision_permission_provider=lambda: "ask",
    )
    res = exe.run_task("Try clicking")
    assert res["status"] == "success"
    assert bridge.clicked_coords == []
    tool_msgs = [
        m
        for m in model.seen_messages[1]
        if isinstance(m, ToolMessage) and "BLOCKED" in m.content
    ]
    assert len(tool_msgs) == 1


def test_vision_fallback_respects_approval_and_resets_per_task():
    bridge = _FakeBridge()
    comp = WindowsAutomationComputer(bridge=bridge)
    approvals_seen: list[tuple[str, str]] = []

    def approve_vision(action, detail):
        approvals_seen.append((action, detail))
        return True

    model = _ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "1",
                        "name": "request_vision_access",
                        "args": {"reason": "Custom canvas has no UIA labels"},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "2", "name": "click_at", "args": {"x": 500, "y": 500}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "3",
                        "name": "task_complete",
                        "args": {"summary": "Clicked with vision fallback."},
                    }
                ],
            ),
        ]
    )
    exe = Executor(
        computer=comp,
        model=model,
        vision_mode="tree_first",
        vision_permission_provider=lambda: "ask",
    )
    prev = events.get_approver()
    events.set_approver(approve_vision)
    try:
        res = exe.run_task("Click custom canvas")
    finally:
        events.set_approver(prev)

    assert res["status"] == "success"
    assert any(a == "vision_access" for a, _ in approvals_seen)
    assert len(bridge.clicked_coords) == 1
    # Vision must reset to locked after task completion
    assert exe._vision_unlocked is False


def test_vision_never_setting_blocks_without_prompting():
    bridge = _FakeBridge()
    comp = WindowsAutomationComputer(bridge=bridge)
    prompted = False

    def should_not_prompt(a, d):
        nonlocal prompted
        prompted = True
        return True

    model = _ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "1",
                        "name": "request_vision_access",
                        "args": {"reason": "Need screen"},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "2", "name": "click_at", "args": {"x": 100, "y": 100}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "3",
                        "name": "needs_clarification",
                        "args": {"question": "Vision is disabled."},
                    }
                ],
            ),
        ]
    )
    exe = Executor(
        computer=comp,
        model=model,
        vision_mode="tree_first",
        vision_permission_provider=lambda: "never",
    )
    prev = events.get_approver()
    events.set_approver(should_not_prompt)
    try:
        res = exe.run_task("Click invisible control")
    finally:
        events.set_approver(prev)

    assert res["status"] == "needs_clarification"
    assert prompted is False
    assert bridge.clicked_coords == []


# ---------------------------------------------------------------------------
# 3. Split-screen, swap, screenshot, system usage & verifier
# ---------------------------------------------------------------------------


def test_split_screen_and_swap_verified_by_verifier():
    bridge = _FakeBridge()
    comp = WindowsAutomationComputer(bridge=bridge)
    verifier = WindowsAutomationVerifier()

    with patch(
        "major_browser_agent.computers.windows_automation.system_controls.get_work_area",
        return_value=(0, 0, 1920, 1040),
    ):
        msg1 = comp._split_screen_impl("Notepad", "Chrome")
        assert "LEFT='Untitled - Notepad'" in msg1
        assert comp.windows[0]["x"] if hasattr(comp, "windows") else True
        assert bridge.windows[0]["x"] == 0.0 and bridge.windows[0]["width"] == 960.0
        assert bridge.windows[1]["x"] == 960.0 and bridge.windows[1]["width"] == 960.0

        ok1, _ = verifier.verify(
            "split screen",
            SimpleNamespace(status="success", summary=msg1),
            comp,
        )
        assert ok1 is True

        msg2 = comp._swap_split_windows_impl()
        assert "LEFT is now 'Google Chrome'" in msg2
        assert bridge.windows[1]["x"] == 0.0
        assert bridge.windows[0]["x"] == 960.0

        ok2, _ = verifier.verify(
            "swap split",
            SimpleNamespace(status="success", summary=msg2),
            comp,
        )
        assert ok2 is True


def test_screenshot_save_and_system_usage(tmp_path):
    out_path, data = system_controls.save_screenshot_png(
        png_bytes=b"\x89PNG\r\n\x1a\nTEST", save_dir=tmp_path
    )
    assert data.startswith(b"\x89PNG")
    assert out_path.endswith(".png")

    usage = system_controls.get_system_usage()
    assert "cpu_percent" in usage
    assert "memory_total_gb" in usage
    formatted = system_controls.format_system_usage(usage)
    assert "CPU:" in formatted and "RAM:" in formatted


def test_planner_atlas_core_windows_backend_end_to_end():
    bridge = _FakeBridge()
    comp = WindowsAutomationComputer(bridge=bridge)
    model = _ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "get_system_usage", "args": {}}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "2",
                        "name": "task_complete",
                        "args": {"summary": "CPU is 12%, RAM 40%."},
                    }
                ],
            ),
        ]
    )
    exe = Executor(
        computer=comp,
        model=model,
        vision_mode="tree_first",
        vision_permission_provider=lambda: "ask",
    )
    core = AtlasCore(
        computer=comp,
        executor=exe,
        model=model,
        policy=ApprovalPolicy(),
        verifier=WindowsAutomationVerifier(),
    )
    planner = Planner(executor=None, model=None, windows_core=core)
    res = planner.run("check cpu usage and battery")
    assert res["status"] == "success"
    assert "CPU" in res["summary"]


def test_settings_store_persists_windows_automation_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(
        settings_store, "settings_path", lambda *_args: tmp_path / "settings.json"
    )
    settings_store.save_patch(
        {
            "windows_automation_enabled": False,
            "windows_vision_permission": "never",
            "windows_capture_scope": "desktop",
        }
    )
    loaded = settings_store.saved_overrides()
    assert loaded["windows_automation_enabled"] is False
    assert loaded["windows_vision_permission"] == "never"
    assert loaded["windows_capture_scope"] == "desktop"
    with pytest.raises(ValueError):
        settings_store.coerce("windows_vision_permission", "invalid")


def test_browser_tree_first_auto_dom_refresh_and_setting(tmp_path, monkeypatch):
    from major_browser_agent.computers.computer import Computer, EnvState

    monkeypatch.setattr(
        settings_store, "settings_path", lambda *_args: tmp_path / "settings.json"
    )
    settings_store.save_patch({"browser_vision_mode": "tree_first"})
    assert settings_store.saved_overrides()["browser_vision_mode"] == "tree_first"
    with pytest.raises(ValueError):
        settings_store.coerce("browser_vision_mode", "bad_mode")

    class _FakeBrowser(Computer):
        supports_browser_tabs = True

        def __init__(self):
            self.url = "https://example.com"
            self.read_calls = 0

        def screen_size(self):
            return (1280, 720)

        def open_web_browser(self):
            return self.current_state()

        def click_at(self, x, y):
            return self.current_state()

        def hover_at(self, x, y):
            return self.current_state()

        def type_text_at(self, x, y, text, press_enter, clear_before_typing):
            return self.current_state()

        def scroll_document(self, direction):
            return self.current_state()

        def scroll_at(self, x, y, direction, magnitude):
            return self.current_state()

        def wait_5_seconds(self):
            return self.current_state()

        def go_back(self):
            return self.current_state()

        def go_forward(self):
            return self.current_state()

        def search(self):
            return self.current_state()

        def navigate(self, url):
            self.url = url
            return self.current_state()

        def key_combination(self, keys):
            return self.current_state()

        def drag_and_drop(self, x, y, destination_x, destination_y):
            return self.current_state()

        def current_state(self):
            return EnvState(screenshot=b"\x89PNG\r\n\x1a\nBROWSER", url=self.url)

        def read_page(self, max_chars=4000):
            self.read_calls += 1
            return f"URL: {self.url}\nL0 button: 'Play'"

    comp = _FakeBrowser()
    model = _ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "1",
                        "name": "navigate",
                        "args": {"url": "https://www.youtube.com/results?search_query=lofi"},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "2",
                        "name": "task_complete",
                        "args": {"summary": "Navigated via DOM-first."},
                    }
                ],
            ),
        ]
    )
    exe = Executor(
        computer=comp,
        model=model,
        vision_mode="tree_first",
        vision_permission_provider=lambda: "always",
    )
    prev = events.get_approver()
    events.set_approver(lambda a, d: True)
    try:
        res = exe.run_task("Search lofi on YouTube")
    finally:
        events.set_approver(prev)

    assert res["status"] == "success"
    assert comp.read_calls == 2  # Turn 0 + auto-refresh after navigate
    tool_msgs = [m for m in model.seen_messages[1] if isinstance(m, ToolMessage)]
    assert any("[Updated DOM]" in m.content for m in tool_msgs)
    for batch in model.seen_messages:
        for msg in batch:
            if isinstance(msg, HumanMessage) and isinstance(msg.content, list):
                assert not any(item.get("type") == "image_url" for item in msg.content)


# ---------------------------------------------------------------------------
# 6. Installed app vs website routing & UWP/Store app name matching
# ---------------------------------------------------------------------------


def test_app_vs_site_routing_prefers_installed_windows_apps(monkeypatch):
    from major_browser_agent.computers.windows_automation import system_controls
    from major_browser_agent.understanding import understand

    fake_apps = [
        {
            "name": "ChatGPT",
            "pid": 0,
            "running": False,
            "bundle_id": "OpenAI.Codex_2p2nqsd0c76g0",
            "launch_path": "shell:appsFolder\\OpenAI.Codex_2p2nqsd0c76g0!App",
            "kind": "uwp",
        },
        {
            "name": "Asphalt Legends",
            "pid": 0,
            "running": False,
            "bundle_id": "A278AB0D.Asphalt9_h6adky7gbf63m",
            "launch_path": "shell:appsFolder\\A278AB0D.Asphalt9_h6adky7gbf63m!Asphalt9",
            "kind": "uwp",
        },
        {
            "name": "Google Chrome",
            "pid": 0,
            "running": False,
            "bundle_id": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "launch_path": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "kind": "desktop",
        },
    ]
    monkeypatch.setattr(
        system_controls, "list_installed_apps_cached", lambda **kw: fake_apps
    )

    u_chatgpt = understand("open chatgpt")
    assert u_chatgpt.kind == "windows_automation"
    assert u_chatgpt.site is None

    u_asphalt = understand("open asphalt 9")
    assert u_asphalt.kind == "windows_automation"
    assert u_asphalt.site is None

    # Explicit web intents stay in Browser-Executor
    assert understand("open chatgpt.com").kind == "browser"
    assert understand("open chatgpt website").kind == "browser"
    assert understand("open chatgpt in chrome").kind == "browser"
    assert understand("go to chatgpt").kind == "browser"

    # Canonical sites must not false-match Chrome or OpenAI.Codex
    assert understand("Open Google").kind == "browser"
    assert understand("Open OpenAI").kind == "browser"


def test_match_installed_apps_resolves_asphalt9_bundle():
    from major_browser_agent.computers.windows_automation import system_controls

    apps = [
        {
            "name": "Asphalt Legends",
            "running": False,
            "bundle_id": "A278AB0D.Asphalt9_h6adky7gbf63m",
            "launch_path": "shell:appsFolder\\A278AB0D.Asphalt9_h6adky7gbf63m!Asphalt9",
            "kind": "uwp",
        }
    ]
    matched = system_controls.match_installed_apps("asphalt 9", apps, strict=False)
    assert matched and matched[0]["name"] == "Asphalt Legends"


# ---------------------------------------------------------------------------
# 7. Split-screen fixes: ToolResult.is_error fallback, aliases, MRU, verification
# ---------------------------------------------------------------------------


def test_cua_bridge_set_window_frame_falls_back_to_win32_on_is_error(monkeypatch):
    from major_browser_agent.computers.windows_automation.cua_bridge import CuaBridge
    from major_browser_agent.computers.windows_automation import system_controls

    class FakeDriver:
        async def set_window_frame(self, inp):
            return SimpleNamespace(is_error=True, text="rejected by cua")

    bridge = CuaBridge()
    bridge._started = True
    bridge._driver = FakeDriver()
    bridge._run = lambda coro, timeout=30.0: __import__("asyncio").run(coro)

    win32_calls = []
    monkeypatch.setattr(system_controls, "is_windows", lambda: True)
    monkeypatch.setattr(system_controls, "restore_if_iconic_or_zoomed_win32", lambda hwnd: True)
    monkeypatch.setattr(
        system_controls,
        "set_window_frame_win32",
        lambda hwnd, x, y, w, h: win32_calls.append((hwnd, x, y, w, h)) or True,
    )

    res = bridge.set_window_frame(123, 999, 0.0, 0.0, 960.0, 1040.0)
    assert res["ok"] is True
    assert res["fallback"] == "win32"
    assert win32_calls == [(999, 0.0, 0.0, 960.0, 1040.0)]


def test_find_window_supports_aliases_mru_and_reports_bounds_in_read_page():
    bridge = _FakeBridge()
    bridge.windows = [
        {
            "window_id": 201,
            "pid": 2001,
            "app_name": "chrome.exe",
            "title": "Other Tab - Chromium",
            "x": 0.0,
            "y": 0.0,
            "width": 1707.0,
            "height": 912.0,
            "minimized": False,
            "is_on_screen": True,
        },
        {
            "window_id": 202,
            "pid": 2001,
            "app_name": "chrome.exe",
            "title": "Luis Fonsi - Despacito - Chromium",
            "x": 0.0,
            "y": 0.0,
            "width": 1707.0,
            "height": 912.0,
            "minimized": False,
            "is_on_screen": True,
        },
        {
            "window_id": 301,
            "pid": 3001,
            "app_name": "Code.exe",
            "title": ".env.example - Visual Studio Code",
            "x": 0.0,
            "y": 0.0,
            "width": 1707.0,
            "height": 912.0,
            "minimized": False,
            "is_on_screen": True,
        },
    ]
    comp = WindowsAutomationComputer(bridge=bridge)

    # Alias: "VS Code" resolves to Code.exe / Visual Studio Code
    vsc = comp._find_window("VS Code", exclude_atlas=False)
    assert vsc is not None and vsc["window_id"] == 301

    # Focusing window 202 first puts it in MRU so split_screen("Chrome", "VS Code") picks 202 over 201
    comp._set_active_window(bridge.windows[1])
    with patch(
        "major_browser_agent.computers.windows_automation.system_controls.get_work_area",
        return_value=(0, 0, 1707, 912),
    ):
        msg = comp._split_screen_impl("Chrome", "VS Code")
    assert "Luis Fonsi - Despacito" in msg
    assert "Visual Studio Code" in msg
    assert any(c[0] == 202 for c in bridge.frame_calls)
    assert any(c[0] == 301 for c in bridge.frame_calls)

    page_text = comp.read_page()
    assert "853x912 @ 0,0" in page_text


def test_split_screen_reports_failure_if_bounds_did_not_change():
    class NoOpFrameBridge(_FakeBridge):
        def set_window_frame(self, pid, window_id, x, y, width, height):
            self.frame_calls.append((window_id, x, y, width, height))
            return {"ok": True}  # Deliberately leaves self.windows at 1920x1040

    bridge = NoOpFrameBridge()
    bridge.windows[0]["width"] = 1920.0
    bridge.windows[1]["width"] = 1920.0
    comp = WindowsAutomationComputer(bridge=bridge)

    with patch(
        "major_browser_agent.computers.windows_automation.system_controls.get_work_area",
        return_value=(0, 0, 1920, 1040),
    ):
        msg = comp._split_screen_impl("Notepad", "Chrome")
    assert "could not be verified" in msg.lower()


# ---------------------------------------------------------------------------
# 8. CUA CaptureScope.WINDOW guarantee, PrintWindow isolation & Notepad typing
# ---------------------------------------------------------------------------


def test_cua_bridge_starts_in_window_scope_even_when_capture_scope_is_desktop(monkeypatch):
    import cua_driver
    from major_browser_agent.computers.windows_automation.cua_bridge import CuaBridge

    seen_scopes = []

    class FakeDriver:
        async def start_session(self, inp):
            seen_scopes.append(inp.capture_scope)
            return SimpleNamespace(state=SimpleNamespace(session=inp.session))

        async def type_text(self, inp):
            return SimpleNamespace(is_error=True, text="type_text failed cleanly")

        async def end_session(self, inp):
            return None

        async def shutdown(self):
            return None

    monkeypatch.setattr(
        cua_driver.CuaDriver,
        "create_configured_with_authorization_host",
        staticmethod(lambda opts, host: FakeDriver()),
    )

    bridge = CuaBridge(capture_scope="desktop")
    bridge.start()
    try:
        assert seen_scopes == [cua_driver.CaptureScope.WINDOW]
        with pytest.raises(RuntimeError, match="type_text failed cleanly"):
            bridge.type_text("hello", pid=1, window_id=1)
    finally:
        bridge.close()


def test_window_scope_vision_capture_excludes_desktop_and_atlas(monkeypatch):
    from major_browser_agent.computers.windows_automation import system_controls

    class WindowNoImgBridge(_FakeBridge):
        def __init__(self):
            super().__init__()
            self.desktop_called = False

        def get_window_state(self, *args, **kwargs):
            return SimpleNamespace(snapshot_id="s", elements=[], images=[])

        def get_desktop_state(self, max_image_dimension=1280):
            self.desktop_called = True
            return SimpleNamespace(images=[SimpleNamespace(data=b"DESKTOP", base64=None)])

    bridge = WindowNoImgBridge()
    comp = WindowsAutomationComputer(capture_scope="window", bridge=bridge)
    comp._set_active_window(bridge.windows[0])

    monkeypatch.setattr(
        system_controls, "capture_window_png_win32", lambda hwnd: b"\x89PNG\r\n\x1a\nWINONLY"
    )
    monkeypatch.setattr(
        system_controls,
        "capture_desktop_png",
        lambda: (_ for _ in ()).throw(AssertionError("desktop capture must not run")),
    )

    state = comp.current_state(allow_capture=True)
    assert state.screenshot == b"\x89PNG\r\n\x1a\nWINONLY"
    assert bridge.desktop_called is False


def test_notepad_type_into_uses_set_value_and_single_coord_scaling(monkeypatch):
    from major_browser_agent.computers.windows_automation import system_controls

    class TypingBridge(_FakeBridge):
        def __init__(self):
            super().__init__()
            self.set_values: list[tuple[str, str]] = []
            self.typed: list[tuple[str, int, int]] = []
            self.hotkeys: list[list[str]] = []

        def get_window_state(self, pid, window_id, **kwargs):
            return SimpleNamespace(
                snapshot_id="s-pad",
                elements=[
                    SimpleNamespace(
                        element_index=0,
                        role="document",
                        label="Text editor",
                        value="",
                        is_password=False,
                        enabled=True,
                        actions=["set_value"],
                        element_token="tok-doc",
                        frame=SimpleNamespace(x=10.0, y=50.0, width=780.0, height=500.0),
                    )
                ],
                degraded=False,
                degraded_reason=None,
                tree_markdown="",
                images=[],
            )

        def set_value(self, pid, window_id, element_token, value):
            self.set_values.append((element_token, value))

        def type_text(self, text, *, pid=None, window_id=None):
            self.typed.append((text, pid, window_id))

        def hotkey(self, keys, *, pid=None, window_id=None):
            self.hotkeys.append(keys)

        def press_key(self, key, *, pid=None, window_id=None):
            pass

    bridge = TypingBridge()
    comp = WindowsAutomationComputer(capture_scope="window", bridge=bridge)
    comp._set_active_window(bridge.windows[0])  # width=800, height=600

    # Target with [set_value] and clear_before_typing=True uses CUA set_value directly
    comp.type_into("editor", "Jensen Huang leads NVIDIA.", False, True)
    assert bridge.set_values == [("tok-doc", "Jensen Huang leads NVIDIA.")]
    assert bridge.hotkeys == []

    # Executor scales 0..1000 once via comp.screen_size() -> (800, 600); comp must NOT double-scale
    assert comp.screen_size() == (800, 600)
    exe = Executor(computer=comp, model=_ScriptedModel([]), vision_mode="always")
    assert exe._denormalize_x(500) == 400
    assert exe._denormalize_y(250) == 150
    comp.click_at(exe._denormalize_x(500), exe._denormalize_y(250))
    assert bridge.clicked_coords == [(400, 150)]

    # And when UIA returns zero elements on Notepad, type_into falls back cleanly
    monkeypatch.setattr(system_controls, "focus_window_win32", lambda hwnd: True)
    comp._elements_by_label = []
    bridge.get_window_state = lambda *a, **kw: SimpleNamespace(
        snapshot_id="s-empty",
        elements=[],
        degraded=True,
        degraded_reason="no elements",
        tree_markdown="",
        images=[],
    )
    comp.type_into("editor", "100 words about Jensen.", False, False)
    assert bridge.typed[-1] == ("100 words about Jensen.", 1001, 101)


def test_cua_bridge_call_tool_escalates_background_to_foreground_and_normalizes_keys(monkeypatch):
    import json
    import cua_driver
    from major_browser_agent.computers.windows_automation.cua_bridge import CuaBridge
    from major_browser_agent.computers.windows_automation import system_controls

    calls: list[tuple[str, dict]] = []

    class EscalatingDriver:
        async def start_session(self, inp):
            return SimpleNamespace(state=SimpleNamespace(session=inp.session))

        async def call_tool(self, name, args_json):
            payload = json.loads(args_json)
            calls.append((name, payload))
            if payload.get("delivery_mode") == "background":
                return SimpleNamespace(
                    is_error=True,
                    text="background_unavailable: CoreInput drops WM_CHAR",
                )
            return SimpleNamespace(is_error=False, text="ok")

        async def end_session(self, inp):
            return None

        async def shutdown(self):
            return None

    monkeypatch.setattr(
        cua_driver.CuaDriver,
        "create_configured_with_authorization_host",
        staticmethod(lambda opts, host: EscalatingDriver()),
    )
    monkeypatch.setattr(system_controls, "focus_window_win32", lambda hwnd: True)

    bridge = CuaBridge(capture_scope="window")
    bridge.start()
    try:
        bridge.hotkey(["control", "a"], pid=10, window_id=20)
        assert calls[0][0] == "hotkey"
        assert calls[0][1]["keys"] == ["ctrl", "a"]
        assert calls[0][1]["delivery_mode"] == "background"
        assert calls[1][0] == "hotkey"
        assert calls[1][1]["keys"] == ["ctrl", "a"]
        assert calls[1][1]["delivery_mode"] == "foreground"

        bridge.set_value(10, 20, "s00000001:0", "hello notepad")
        assert calls[-2][0] == "set_value" and calls[-2][1]["delivery_mode"] == "background"
        assert calls[-1][0] == "set_value" and calls[-1][1]["delivery_mode"] == "foreground"
        assert calls[-1][1]["value"] == "hello notepad"
    finally:
        bridge.close()


def test_open_app_vendor_prefix_and_turn0_environment_knowledge(monkeypatch):
    from major_browser_agent.computers.windows_automation import system_controls
    from major_browser_agent.understanding import understand

    apps = [
        {
            "name": "Excel",
            "pid": 0,
            "running": False,
            "bundle_id": r"C:\Program Files\Microsoft Office\root\Office16\EXCEL.EXE",
            "launch_path": r"C:\Program Files\Microsoft Office\root\Office16\EXCEL.EXE",
            "kind": "desktop",
        },
        {
            "name": "Google Chrome",
            "pid": 0,
            "running": False,
            "bundle_id": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "launch_path": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "kind": "desktop",
        },
    ]

    for query in ("Excel", "Microsoft Excel", "ms excel", "Excel (desktop)", "Excel app"):
        m = system_controls.match_installed_apps(query, apps, strict=False)
        assert m and m[0]["name"] == "Excel"

    apps_with_teams = [
        *apps,
        {
            "name": "Microsoft Teams",
            "pid": 0,
            "running": False,
            "bundle_id": "MSTeams_8wekyb3d8bbwe!MSTeams",
            "launch_path": "shell:appsFolder\\MSTeams_8wekyb3d8bbwe!MSTeams",
            "kind": "uwp",
        },
    ]
    monkeypatch.setattr(
        system_controls, "list_installed_apps_cached", lambda **kw: apps_with_teams
    )
    assert understand("open microsoft excel").kind == "windows_automation"
    assert understand("open ms excel please").kind == "windows_automation"
    assert understand("open ms teams").kind == "windows_automation"
    assert understand("Open Google").kind == "browser"  # Never false-matches Chrome

    # Turn-0 read_page skips Program Manager and task_context injects matching apps
    bridge = _FakeBridge()
    bridge.apps = apps
    bridge.windows = [
        {
            "window_id": 10,
            "pid": 100,
            "app_name": "explorer.exe",
            "title": "Program Manager",
            "x": 0.0,
            "y": 0.0,
            "width": 1920.0,
            "height": 1080.0,
            "minimized": False,
            "is_on_screen": True,
        },
        *bridge.windows,
    ]
    comp = WindowsAutomationComputer(capture_scope="window", bridge=bridge)
    page_text = comp.read_page()
    assert "Active Window: Program Manager" not in page_text

    model = _ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "1", "name": "task_complete", "args": {"summary": "Opened Excel"}}
                ],
            )
        ]
    )
    exe = Executor(
        computer=comp,
        model=model,
        vision_mode="tree_first",
        vision_permission_provider=lambda: "ask",
    )
    res = exe.run_task("Open Microsoft Excel on the Windows desktop")
    assert res["status"] == "success"
    initial_prompt = model.seen_messages[0][1].content
    assert "[Environment Knowledge]" in initial_prompt
    assert "Excel" in initial_prompt


def test_session_lazy_ensures_windows_backend_when_planner_calls_run_windows_task(
    monkeypatch, tmp_path
):
    from langchain_core.messages import SystemMessage
    from major_browser_agent import main

    planner_model = _ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-win-1",
                        "name": "run_windows_task",
                        "args": {"task": "Open Excel"},
                    }
                ],
            ),
            AIMessage(content="Opened Microsoft Excel."),
        ]
    )

    class _FakeWinCore:
        def __init__(self):
            self.tasks: list[str] = []

        def execute_task(self, task, options=None, approval_handler=None):
            self.tasks.append(task)
            return SimpleNamespace(
                to_dict=lambda: {
                    "status": "success",
                    "summary": "Launched Excel.",
                    "milestones": ["open_app"],
                    "verified": True,
                    "verification_details": "Excel running",
                    "clarification_question": None,
                }
            )

        def close(self):
            pass

    fake_win_core = _FakeWinCore()
    built_win_calls = []

    monkeypatch.setattr(main, "build_model", lambda *a, **kw: planner_model)
    monkeypatch.setattr(
        main.Session,
        "_build_windows_core_static",
        staticmethod(
            lambda settings, planner_model=None: (
                built_win_calls.append(True) or fake_win_core
            )
        ),
    )

    settings = {
        **main.DEFAULTS,
        "planner_provider": "custom",
        "executor_provider": "custom",
        "model": "bonsai-9b",
        "executor_model": "bonsai-9b",
        "custom_endpoint_url": "http://127.0.0.1:8081/v1",
    }
    session = main.Session(settings)
    # Start Planner with needs_windows=False (simulates prior chat or non-windows NLU route)
    session._ensure_planner(needs_browser=False, needs_terminal=False, needs_windows=False)
    session._planner._memory_path = tmp_path / "remember.md"
    session._planner._memory_path.write_text("# User Memory\n", encoding="utf-8")

    assert session.windows_core is None
    reply = session._planner.chat("open ms excel please")

    assert reply == "Opened Microsoft Excel."
    assert len(built_win_calls) == 1
    assert session.windows_core is fake_win_core
    assert fake_win_core.tasks == ["Open Excel"]
    # Also confirm only one SystemMessage at index 0 is sent (required by local Jinja servers)
    first_batch = planner_model.seen_messages[0]
    assert isinstance(first_batch[0], SystemMessage)
    assert sum(1 for m in first_batch if isinstance(m, SystemMessage)) == 1


