"""Sync bridge around cua_driver's async Rust SDK + ATLAS DriverAuthorizationHost."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from typing import Any, Callable, Optional

from . import system_controls


class CuaBridge:
    """Runs CuaDriver in a dedicated asyncio worker thread and exposes sync calls."""

    def __init__(
        self,
        capture_scope: str = "window",
        auth_callback: Optional[Callable[[str, str], bool]] = None,
        driver_factory: Optional[Callable[[], Any]] = None,
    ):
        self._capture_scope_name = (capture_scope or "window").strip().lower()
        self._auth_callback = auth_callback
        self._driver_factory = driver_factory

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._driver: Any = None
        self._session_id: str = f"atlas-win-{uuid.uuid4().hex[:8]}"
        self._started = False
        self._lock = threading.Lock()

    def set_auth_callback(self, callback: Optional[Callable[[str, str], bool]]) -> None:
        self._auth_callback = callback

    @property
    def session_id(self) -> str:
        return self._session_id

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            ready_evt = threading.Event()
            err_box: list[BaseException] = []

            def _worker() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._loop = loop
                ready_evt.set()
                loop.run_forever()

            self._thread = threading.Thread(
                target=_worker, name="atlas-cua-loop", daemon=True
            )
            self._thread.start()
            ready_evt.wait(timeout=5)
            try:
                self._run(self._async_start(), timeout=20.0)
                self._started = True
            except BaseException as exc:
                err_box.append(exc)
                self._shutdown_loop()
                raise err_box[0]

    def _run(self, coro: Any, timeout: float = 30.0) -> Any:
        if self._loop is None:
            raise RuntimeError("CuaBridge event loop is not running.")
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    async def _async_start(self) -> None:
        if self._driver_factory is not None:
            self._driver = self._driver_factory()
            return

        import cua_driver

        bridge = self

        class _AtlasAuthHost(cua_driver.DriverAuthorizationHost):
            async def authorize(
                self, request: cua_driver.DriverAuthorizationRequest
            ) -> cua_driver.DriverAuthorizationDecision:
                allowed = True
                if bridge._auth_callback is not None:
                    detail = (
                        f"[CUA:{request.risk_class}] {request.human_summary}"
                        if request.human_summary
                        else f"CUA escalation: {request.risk_class}"
                    )
                    allowed = await asyncio.to_thread(
                        bridge._auth_callback, "cua_driver_escalation", detail
                    )
                action = (
                    cua_driver.DriverAuthorizationAction.ALLOW
                    if allowed
                    else cua_driver.DriverAuthorizationAction.DENY
                )
                return cua_driver.DriverAuthorizationDecision(
                    action=action, request_digest=request.request_digest
                )

        opts = cua_driver.ConfiguredDriverOptions(
            claude_code_compatibility=False,
            authorization=cua_driver.RuntimeAuthorizationOptions(
                allowed_modes=[cua_driver.SessionPermissionMode.STANDARD],
                compatibility_mode=cua_driver.SessionPermissionMode.STANDARD,
                compatibility_bounded_manifest_path=None,
                unrestricted_acknowledged=False,
                max_session_ttl_seconds=3600,
                max_idle_ttl_seconds=900,
            ),
        )
        self._driver = cua_driver.CuaDriver.create_configured_with_authorization_host(
            opts, _AtlasAuthHost()
        )
        # Always run CuaDriver in WINDOW scope so UIA accessibility trees
        # (get_window_state) and ActionTarget.WINDOW inputs are never disabled.
        # Full-desktop screenshots are handled independently when requested.
        out = await self._driver.start_session(
            cua_driver.StartSessionInput(
                session=self._session_id,
                capture_scope=cua_driver.CaptureScope.WINDOW,
                cursor_theme=None,
                cursor_motion=None,
            )
        )
        self._session_id = out.state.session

    @staticmethod
    def _checked(res: Any, op: str) -> Any:
        if getattr(res, "is_error", False):
            msg = getattr(res, "text", None) or f"{op} returned an error"
            raise RuntimeError(str(msg))
        return res

    _KEY_ALIASES: dict[str, str] = {
        "control": "ctrl",
        "ctl": "ctrl",
        "lcontrol": "ctrl",
        "rcontrol": "ctrl",
        "command": "win",
        "super": "win",
        "meta": "win",
        "windows": "win",
        "option": "alt",
        "enter": "return",
        "esc": "escape",
    }

    @classmethod
    def _normalize_key(cls, key: str) -> str:
        k = (key or "").strip().lower()
        return cls._KEY_ALIASES.get(k, k)

    @staticmethod
    def _should_escalate_foreground(err_text: str) -> bool:
        low = (err_text or "").lower()
        if any(tok in low for tok in ("denied", "cancel", "closed, stale, or invalid")):
            return False
        return True

    def _call_tool_with_escalation(
        self,
        tool_name: str,
        payload: dict[str, Any],
        *,
        allow_foreground: bool = True,
    ) -> Any:
        """Invoke CUA's full tool surface with background-first -> foreground escalation."""
        base = {k: v for k, v in payload.items() if v is not None}
        base["session"] = self._session_id
        bg = dict(base)
        bg["delivery_mode"] = "background"

        bg_err: str | None = None
        try:
            res = self._run(self._driver.call_tool(tool_name, json.dumps(bg)))
            if not getattr(res, "is_error", False):
                return res
            bg_err = str(getattr(res, "text", None) or f"{tool_name} failed")
        except Exception as exc:
            bg_err = f"{type(exc).__name__}: {exc}"

        if not allow_foreground or not self._should_escalate_foreground(bg_err):
            raise RuntimeError(bg_err)

        fg = dict(base)
        fg["delivery_mode"] = "foreground"
        res = self._run(self._driver.call_tool(tool_name, json.dumps(fg)))
        return self._checked(res, tool_name)

    def close(self) -> None:
        with self._lock:
            if not self._started and self._loop is None:
                return
            try:
                if self._loop is not None and self._driver is not None:
                    self._run(self._async_close(), timeout=5.0)
            except Exception:
                pass
            finally:
                self._started = False
                self._driver = None
                self._shutdown_loop()

    async def _async_close(self) -> None:
        if self._driver is None:
            return
        try:
            import cua_driver

            await self._driver.end_session(
                cua_driver.EndSessionInput(session=self._session_id)
            )
        except Exception:
            pass
        try:
            await self._driver.shutdown()
        except Exception:
            pass

    def _shutdown_loop(self) -> None:
        loop, self._loop = self._loop, None
        thread, self._thread = self._thread, None
        if loop is not None:
            try:
                loop.call_soon_threadsafe(loop.stop)
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2)

    # ------------------------------------------------------------------
    # Wrapped CUA operations
    # ------------------------------------------------------------------

    def list_windows(self, on_screen_only: bool = True) -> list[dict[str, Any]]:
        self.start()
        import cua_driver

        out = self._run(
            self._driver.list_windows(
                cua_driver.ListWindowsInput(pid=None, on_screen_only=on_screen_only)
            )
        )
        windows = []
        for w in getattr(out, "windows", []) or []:
            b = getattr(w, "bounds", None)
            windows.append(
                {
                    "window_id": int(w.window_id),
                    "pid": int(w.pid or 0),
                    "app_name": str(w.app_name or ""),
                    "title": str(w.title or ""),
                    "x": float(b.x) if b else 0.0,
                    "y": float(b.y) if b else 0.0,
                    "width": float(b.width) if b else 0.0,
                    "height": float(b.height) if b else 0.0,
                    "minimized": bool(w.minimized),
                    "is_on_screen": bool(w.is_on_screen),
                }
            )
        if not windows and system_controls.is_windows():
            windows = system_controls.enum_visible_windows_win32()
        return windows

    def list_apps(self) -> list[dict[str, Any]]:
        self.start()
        import cua_driver

        out = self._run(self._driver.list_apps(cua_driver.ListAppsInput()))
        apps = []
        for a in getattr(out, "apps", []) or []:
            apps.append(
                {
                    "name": str(a.name or ""),
                    "pid": int(a.pid or 0),
                    "running": bool(a.running),
                    "bundle_id": str(a.bundle_id or ""),
                    "launch_path": str(a.launch_path or ""),
                    "kind": str(a.kind or ""),
                }
            )
        return apps

    def get_screen_size(self) -> tuple[int, int]:
        self.start()
        import cua_driver

        try:
            res = self._run(
                self._driver.get_screen_size(
                    cua_driver.GetScreenSizeInput(session=self._session_id)
                )
            )
            data = getattr(res, "data", None) or {}
            if isinstance(data, dict) and data.get("width") and data.get("height"):
                return (int(data["width"]), int(data["height"]))
        except Exception:
            pass
        _, _, w, h = system_controls.get_work_area()
        return (w, h)

    def get_window_state(
        self,
        pid: int,
        window_id: int,
        *,
        include_tree: bool = True,
        include_screenshot: bool = False,
        since: str | None = None,
        max_elements: int = 120,
        max_depth: int = 8,
    ) -> Any:
        self.start()
        import cua_driver

        res = self._run(
            self._driver.get_window_state(
                cua_driver.GetWindowStateInput(
                    pid=int(pid),
                    window_id=int(window_id),
                    session=self._session_id,
                    query=None,
                    include_accessibility_tree=include_tree,
                    include_screenshot=include_screenshot,
                    screenshot_out_file=None,
                    max_elements=max_elements,
                    max_depth=max_depth,
                    max_dimension=None,
                    max_image_dimension=1280 if include_screenshot else None,
                    since=since,
                )
            )
        )
        return self._checked(res, "get_window_state")

    def get_desktop_state(self, max_image_dimension: int = 1280) -> Any:
        self.start()
        import cua_driver

        try:
            res = self._run(
                self._driver.get_desktop_state(
                    cua_driver.GetDesktopStateInput(
                        session=self._session_id,
                        screenshot_out_file=None,
                        max_image_dimension=max_image_dimension,
                    )
                )
            )
            if getattr(res, "is_error", False):
                return None
            return res
        except Exception:
            return None

    def set_value(
        self, pid: int, window_id: int, element_token: str, value: str
    ) -> Any:
        self.start()
        if hasattr(self._driver, "call_tool"):
            return self._call_tool_with_escalation(
                "set_value",
                {
                    "element_token": element_token,
                    "value": value,
                    "pid": int(pid),
                    "window_id": int(window_id),
                },
            )
        return self.type_text(value, pid=pid, window_id=window_id)

    def click_element(self, pid: int, window_id: int, element_token: str) -> Any:
        self.start()
        if hasattr(self._driver, "call_tool"):
            return self._call_tool_with_escalation(
                "click",
                {
                    "target": {
                        "kind": "window",
                        "pid": int(pid),
                        "window_id": int(window_id),
                    },
                    "element_token": element_token,
                    "button": "left",
                    "count": 1,
                },
            )
        import cua_driver

        res = self._run(
            self._driver.click(
                cua_driver.ClickInput(
                    target=cua_driver.ActionTarget.WINDOW(
                        pid=int(pid), window_id=int(window_id)
                    ),
                    position=cua_driver.ClickPosition.ELEMENT(
                        element_token=element_token
                    ),
                    delivery_mode=cua_driver.InputDeliveryMode.BACKGROUND,
                    session=self._session_id,
                    button=cua_driver.ClickButton.LEFT,
                    count=1,
                )
            )
        )
        return self._checked(res, "click_element")

    def click_at(
        self,
        x: float,
        y: float,
        *,
        pid: int | None = None,
        window_id: int | None = None,
        button: str = "left",
        count: int = 1,
    ) -> Any:
        self.start()
        btn_str = "right" if button == "right" else "left"
        if hasattr(self._driver, "call_tool"):
            if pid and window_id:
                return self._call_tool_with_escalation(
                    "click",
                    {
                        "target": {
                            "kind": "window",
                            "pid": int(pid),
                            "window_id": int(window_id),
                        },
                        "x": float(x),
                        "y": float(y),
                        "button": btn_str,
                        "count": int(count),
                    },
                )
            res = self._run(
                self._driver.call_tool(
                    "click",
                    json.dumps(
                        {
                            "target": {"kind": "desktop", "display_id": "primary"},
                            "scope": "desktop",
                            "x": float(x),
                            "y": float(y),
                            "button": btn_str,
                            "count": int(count),
                            "delivery_mode": "foreground",
                            "session": self._session_id,
                        }
                    ),
                )
            )
            return self._checked(res, "click_at")

        import cua_driver

        target = (
            cua_driver.ActionTarget.WINDOW(pid=int(pid), window_id=int(window_id))
            if pid and window_id
            else cua_driver.ActionTarget.DESKTOP(display_id="primary")
        )
        btn = (
            cua_driver.ClickButton.RIGHT
            if button == "right"
            else cua_driver.ClickButton.LEFT
        )
        mode = (
            cua_driver.InputDeliveryMode.BACKGROUND
            if pid and window_id
            else cua_driver.InputDeliveryMode.FOREGROUND
        )
        res = self._run(
            self._driver.click(
                cua_driver.ClickInput(
                    target=target,
                    position=cua_driver.ClickPosition.COORDINATES(x=float(x), y=float(y)),
                    delivery_mode=mode,
                    session=self._session_id,
                    button=btn,
                    count=count,
                )
            )
        )
        return self._checked(res, "click_at")

    def move_cursor(
        self, x: float, y: float, *, pid: int | None = None, window_id: int | None = None
    ) -> Any:
        self.start()
        import cua_driver

        target = (
            cua_driver.ActionTarget.WINDOW(pid=int(pid), window_id=int(window_id))
            if pid and window_id
            else cua_driver.ActionTarget.DESKTOP(display_id="primary")
        )
        res = self._run(
            self._driver.move_cursor(
                cua_driver.MoveCursorInput(
                    x=float(x),
                    y=float(y),
                    target=target,
                    scope=None if pid and window_id else cua_driver.DesktopScope.DESKTOP,
                    session=self._session_id,
                )
            )
        )
        return self._checked(res, "move_cursor")

    def type_text(
        self,
        text: str,
        *,
        pid: int | None = None,
        window_id: int | None = None,
        element_token: str | None = None,
        x: float | None = None,
        y: float | None = None,
    ) -> Any:
        self.start()
        if hasattr(self._driver, "call_tool"):
            payload: dict[str, Any] = {"text": text}
            if element_token:
                payload["element_token"] = element_token
                if pid:
                    payload["pid"] = int(pid)
            elif pid and window_id:
                payload["target"] = {
                    "kind": "window",
                    "pid": int(pid),
                    "window_id": int(window_id),
                }
                if x is not None and y is not None:
                    payload["x"] = float(x)
                    payload["y"] = float(y)
            else:
                payload["target"] = {"kind": "desktop", "display_id": "primary"}
                payload["scope"] = "desktop"

            try:
                return self._call_tool_with_escalation(
                    "type_text",
                    payload,
                    allow_foreground=True,
                )
            except Exception as first_exc:
                # If window-scoped foreground type_text still rejects (e.g. deferred
                # CoreInput), focus window explicitly and type at foreground cursor.
                if pid and window_id and not element_token and self._should_escalate_foreground(str(first_exc)):
                    system_controls.focus_window_win32(window_id)
                    fg_desk = {
                        "text": text,
                        "scope": "desktop",
                        "target": {"kind": "desktop", "display_id": "primary"},
                        "delivery_mode": "foreground",
                        "session": self._session_id,
                    }
                    res = self._run(
                        self._driver.call_tool("type_text", json.dumps(fg_desk))
                    )
                    return self._checked(res, "type_text")
                raise

        import cua_driver

        target = (
            cua_driver.ActionTarget.WINDOW(pid=int(pid), window_id=int(window_id))
            if pid and window_id
            else cua_driver.ActionTarget.DESKTOP(display_id="primary")
        )
        res = self._run(
            self._driver.type_text(
                cua_driver.TypeTextInput(
                    text=text,
                    target=target,
                    scope=None if pid and window_id else cua_driver.DesktopScope.DESKTOP,
                    session=self._session_id,
                )
            )
        )
        return self._checked(res, "type_text")

    def hotkey(
        self, keys: list[str], *, pid: int | None = None, window_id: int | None = None
    ) -> Any:
        self.start()
        norm_keys = [self._normalize_key(k) for k in keys if (k or "").strip()]
        if len(norm_keys) == 1:
            return self.press_key(norm_keys[0], pid=pid, window_id=window_id)

        if hasattr(self._driver, "call_tool"):
            payload: dict[str, Any] = {"keys": norm_keys}
            if pid and window_id:
                payload["target"] = {
                    "kind": "window",
                    "pid": int(pid),
                    "window_id": int(window_id),
                }
            else:
                payload["target"] = {"kind": "desktop", "display_id": "primary"}
                payload["scope"] = "desktop"
            try:
                return self._call_tool_with_escalation("hotkey", payload)
            except Exception as first_exc:
                # XAML/UWP targets reject AcceleratorKey background lookup; focus window
                # and dispatch foreground hotkey on desktop scope per CUA docs.
                if pid and window_id and self._should_escalate_foreground(str(first_exc)):
                    system_controls.focus_window_win32(window_id)
                    fg_desk = {
                        "keys": norm_keys,
                        "scope": "desktop",
                        "target": {"kind": "desktop", "display_id": "primary"},
                        "delivery_mode": "foreground",
                        "session": self._session_id,
                    }
                    res = self._run(
                        self._driver.call_tool("hotkey", json.dumps(fg_desk))
                    )
                    return self._checked(res, "hotkey")
                raise

        import cua_driver

        target = (
            cua_driver.ActionTarget.WINDOW(pid=int(pid), window_id=int(window_id))
            if pid and window_id
            else cua_driver.ActionTarget.DESKTOP(display_id="primary")
        )
        res = self._run(
            self._driver.hotkey(
                cua_driver.HotkeyInput(
                    keys=norm_keys,
                    target=target,
                    scope=None if pid and window_id else cua_driver.DesktopScope.DESKTOP,
                    session=self._session_id,
                )
            )
        )
        return self._checked(res, "hotkey")

    def press_key(
        self,
        key: str,
        *,
        modifiers: list[str] | None = None,
        pid: int | None = None,
        window_id: int | None = None,
    ) -> Any:
        self.start()
        norm_key = self._normalize_key(key)
        norm_mods = (
            [self._normalize_key(m) for m in modifiers if (m or "").strip()]
            if modifiers
            else None
        )
        if hasattr(self._driver, "call_tool"):
            payload: dict[str, Any] = {"key": norm_key}
            if norm_mods:
                payload["modifiers"] = norm_mods
            if pid and window_id:
                payload["target"] = {
                    "kind": "window",
                    "pid": int(pid),
                    "window_id": int(window_id),
                }
            else:
                payload["target"] = {"kind": "desktop", "display_id": "primary"}
                payload["scope"] = "desktop"
            return self._call_tool_with_escalation("press_key", payload)

        import cua_driver

        target = (
            cua_driver.ActionTarget.WINDOW(pid=int(pid), window_id=int(window_id))
            if pid and window_id
            else cua_driver.ActionTarget.DESKTOP(display_id="primary")
        )
        res = self._run(
            self._driver.press_key(
                cua_driver.PressKeyInput(
                    key=norm_key,
                    target=target,
                    scope=None if pid and window_id else cua_driver.DesktopScope.DESKTOP,
                    session=self._session_id,
                    modifiers=norm_mods,
                )
            )
        )
        return self._checked(res, "press_key")

    def scroll(
        self,
        x: float,
        y: float,
        direction: str,
        amount: int = 5,
        *,
        pid: int | None = None,
        window_id: int | None = None,
    ) -> Any:
        self.start()
        import cua_driver

        dir_map = {
            "up": cua_driver.ScrollDirection.UP,
            "down": cua_driver.ScrollDirection.DOWN,
            "left": cua_driver.ScrollDirection.LEFT,
            "right": cua_driver.ScrollDirection.RIGHT,
        }
        target = (
            cua_driver.ActionTarget.WINDOW(pid=int(pid), window_id=int(window_id))
            if pid and window_id
            else cua_driver.ActionTarget.DESKTOP(display_id="primary")
        )
        res = self._run(
            self._driver.scroll(
                cua_driver.ScrollInput(
                    x=float(x),
                    y=float(y),
                    direction=dir_map.get(direction.lower(), cua_driver.ScrollDirection.DOWN),
                    target=target,
                    scope=None if pid and window_id else cua_driver.DesktopScope.DESKTOP,
                    session=self._session_id,
                    by=cua_driver.ScrollBy.LINES,
                    amount=max(1, int(amount)),
                )
            )
        )
        return self._checked(res, "scroll")

    def drag(
        self,
        from_x: float,
        from_y: float,
        to_x: float,
        to_y: float,
        *,
        pid: int | None = None,
        window_id: int | None = None,
    ) -> Any:
        self.start()
        import cua_driver

        target = (
            cua_driver.ActionTarget.WINDOW(pid=int(pid), window_id=int(window_id))
            if pid and window_id
            else cua_driver.ActionTarget.DESKTOP(display_id="primary")
        )
        res = self._run(
            self._driver.drag(
                cua_driver.DragInput(
                    from_x=float(from_x),
                    from_y=float(from_y),
                    to_x=float(to_x),
                    to_y=float(to_y),
                    target=target,
                    scope=None if pid and window_id else cua_driver.DesktopScope.DESKTOP,
                    session=self._session_id,
                    duration_ms=250,
                    steps=10,
                    button=cua_driver.ClickButton.LEFT,
                    modifier=None,
                )
            )
        )
        return self._checked(res, "drag")

    def invoke_menu(self, pid: int, window_id: int, path: list[str]) -> Any:
        self.start()
        import cua_driver

        res = self._run(
            self._driver.invoke_menu(
                cua_driver.InvokeMenuInput(
                    pid=int(pid),
                    window_id=int(window_id),
                    path=path,
                    delivery_mode=cua_driver.InputDeliveryMode.BACKGROUND,
                    session=self._session_id,
                )
            )
        )
        return self._checked(res, "invoke_menu")

    def set_window_frame(
        self, pid: int, window_id: int, x: float, y: float, width: float, height: float
    ) -> Any:
        self.start()
        import cua_driver

        if system_controls.is_windows():
            system_controls.restore_if_iconic_or_zoomed_win32(window_id)

        cua_error: str | None = None
        res: Any = None
        try:
            res = self._run(
                self._driver.set_window_frame(
                    cua_driver.SetWindowFrameInput(
                        pid=int(pid),
                        window_id=int(window_id),
                        x=float(x),
                        y=float(y),
                        width=float(width),
                        height=float(height),
                        session=self._session_id,
                    )
                )
            )
            if getattr(res, "is_error", False):
                cua_error = str(getattr(res, "text", None) or "set_window_frame returned error")
        except Exception as exc:
            cua_error = f"{type(exc).__name__}: {exc}"

        if cua_error is None and not system_controls.is_windows():
            return res

        # Even if cua_driver returned without is_error, verify Win32 bounds actually
        # moved close to the requested frame (handles DPI/maximized silent no-ops).
        need_win32 = cua_error is not None
        if not need_win32 and system_controls.is_windows():
            rect = system_controls.get_window_rect_win32(window_id)
            if rect is not None:
                rx, _, rw, _ = rect
                tol = max(140.0, float(width) * 0.25)
                if abs(rw - float(width)) > tol or abs(rx - float(x)) > tol:
                    need_win32 = True

        if not need_win32:
            return res

        if system_controls.set_window_frame_win32(window_id, x, y, width, height):
            return {"ok": True, "fallback": "win32", "cua_error": cua_error}
        return {"ok": False, "error": cua_error or "Win32 SetWindowPos failed"}
