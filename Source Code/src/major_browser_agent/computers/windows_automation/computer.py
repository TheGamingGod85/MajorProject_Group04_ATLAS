"""WindowsAutomationComputer — CUA Accessibility-Tree-first + safe Windows controls."""

from __future__ import annotations

import base64
import time
from typing import Any, Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from ..computer import Computer, EnvState
from . import system_controls
from .cua_bridge import CuaBridge


class _TargetWindowArgs(BaseModel):
    target: str = Field(
        ...,
        description="Window title or app name substring (e.g. 'Notepad', 'Chrome', 'LM Studio')",
    )


class _ListAppsArgs(BaseModel):
    query: str = Field(
        "", description="Optional filter substring for app name (blank returns top apps)"
    )


class _OpenAppArgs(BaseModel):
    app_name: str = Field(
        ...,
        description="Application name to open (e.g. 'Notepad', 'Calculator', 'LM Studio', 'Settings')",
    )


class _SplitScreenArgs(BaseModel):
    left_app: str = Field(
        ...,
        description="Window title or app name for the LEFT half of the screen",
    )
    right_app: str = Field(
        ...,
        description="Window title or app name for the RIGHT half of the screen",
    )


class _MoveWindowSideArgs(BaseModel):
    target: str = Field(..., description="Window title or app name substring")
    side: Literal["left", "right", "maximize", "minimize", "restore"] = Field(
        ..., description="Target layout position"
    )


class _SetVolumeArgs(BaseModel):
    level: Optional[int] = Field(
        None, description="Master volume percentage 0-100 (optional)"
    )
    mute: Optional[bool] = Field(
        None, description="True to mute, False to unmute (optional)"
    )


class _SetBrightnessArgs(BaseModel):
    level: int = Field(..., description="Display brightness percentage 0-100")


class _TakeScreenshotArgs(BaseModel):
    scope: Optional[Literal["desktop", "window"]] = Field(
        None,
        description="Capture 'window' (active target window only, excluding ATLAS) or 'desktop' (entire primary monitor). Defaults to Settings capture scope.",
    )


class _InvokeMenuArgs(BaseModel):
    path: list[str] = Field(
        ...,
        description="Menu path labels in the active window, e.g. ['File', 'Save As...']",
    )


def _extract_png_bytes(state_or_output: Any) -> bytes:
    """Extract raw PNG bytes from a CuaDriver WindowStateOutput or DesktopStateOutput."""
    images = getattr(state_or_output, "images", None) or []
    for img in images:
        data = getattr(img, "data", None)
        if isinstance(data, (bytes, bytearray)) and data:
            return bytes(data)
        b64 = getattr(img, "base64", None) or getattr(img, "data_base64", None)
        if isinstance(b64, str) and b64:
            return base64.b64decode(b64)
    return b""


class WindowsAutomationComputer(Computer):
    """Computer implementation backed by cua-driver UIA trees and safe Windows controls."""

    supports_browser_tabs = False
    default_vision_mode = "tree_first"

    def __init__(
        self,
        capture_scope: str = "window",
        bridge: Optional[CuaBridge] = None,
        approver_callback=None,
    ):
        self._capture_scope_name = (capture_scope or "window").strip().lower()
        self._bridge = bridge or CuaBridge(
            capture_scope=self._capture_scope_name, auth_callback=approver_callback
        )
        self._active_pid: Optional[int] = None
        self._active_window_id: Optional[int] = None
        self._active_title: str = ""
        self._active_bounds: Optional[tuple[float, float, float, float]] = None
        self._last_snapshot_id: Optional[str] = None
        self._ref_map: dict[str, dict[str, Any]] = {}
        self._elements_by_label: list[dict[str, Any]] = []
        self._last_split_pair: Optional[tuple[dict[str, Any], dict[str, Any]]] = None
        self._recent_window_ids: list[int] = []
        self._last_screenshot_path: str = ""
        self._last_action_meta: dict[str, Any] = {}

    def __enter__(self):
        self._bridge.start()
        return self

    def __exit__(self, *args):
        self._bridge.close()

    def set_auth_callback(self, callback) -> None:
        self._bridge.set_auth_callback(callback)

    # ------------------------------------------------------------------
    # Window resolution helpers
    # ------------------------------------------------------------------

    _WINDOW_ALIASES: dict[str, tuple[str, ...]] = {
        "vs code": ("visual studio code", "code.exe", "code"),
        "vscode": ("visual studio code", "code.exe", "code"),
        "visual studio code": ("visual studio code", "code.exe"),
        "chrome": ("chrome.exe", "google chrome", "chromium"),
        "edge": ("msedge.exe", "microsoft edge"),
        "explorer": ("explorer.exe", "file explorer"),
        "file explorer": ("explorer.exe", "file explorer"),
        "terminal": ("windowsterminal", "terminal", "cmd.exe", "powershell"),
        "notepad": ("notepad.exe", "notepad"),
    }

    _IMPLICIT_IGNORE_TITLES = frozenset(
        {"atlas", "program manager", "windows input experience", "pop-uphost", "popuphost"}
    )

    def _find_window(self, query: str = "", exclude_atlas: bool = True) -> Optional[dict[str, Any]]:
        windows = self._bridge.list_windows(on_screen_only=False)
        q = (query or "").strip().lower()
        search_terms = [q] if q else []
        if q in self._WINDOW_ALIASES:
            search_terms.extend(self._WINDOW_ALIASES[q])
        candidates = []
        for w in windows:
            title = (w.get("title") or "").strip()
            app = (w.get("app_name") or "").strip()
            if not title:
                continue
            tl = title.lower()
            if exclude_atlas and not q and tl in self._IMPLICIT_IGNORE_TITLES:
                continue
            if search_terms:
                al = app.lower()
                if any(term in tl or term in al for term in search_terms):
                    candidates.append(w)
            else:
                candidates.append(w)
        if not candidates:
            return None
        # Prefer recently focused windows (when user focused Chrome & VS Code explicitly)
        by_id = {int(w["window_id"]): w for w in candidates}
        for recent_id in self._recent_window_ids:
            if recent_id in by_id and not by_id[recent_id].get("minimized"):
                return by_id[recent_id]
        # Otherwise prefer visible/non-minimized windows first
        on_screen = [w for w in candidates if w.get("is_on_screen") and not w.get("minimized")]
        return on_screen[0] if on_screen else candidates[0]

    def _ensure_target_window(self) -> Optional[dict[str, Any]]:
        if self._active_pid and self._active_window_id:
            windows = self._bridge.list_windows(on_screen_only=False)
            for w in windows:
                if w["window_id"] == self._active_window_id:
                    return w
        win = self._find_window("", exclude_atlas=True)
        if win:
            self._set_active_window(win)
        return win

    def _set_active_window(self, win: dict[str, Any]) -> None:
        self._active_pid = int(win["pid"])
        self._active_window_id = int(win["window_id"])
        self._active_title = str(win.get("title") or win.get("app_name") or "")
        w = float(win.get("width") or 0.0)
        h = float(win.get("height") or 0.0)
        self._active_bounds = (
            (float(win.get("x") or 0.0), float(win.get("y") or 0.0), w, h)
            if w > 0 and h > 0
            else None
        )
        self._last_snapshot_id = None
        wid = self._active_window_id
        self._recent_window_ids = [wid] + [x for x in self._recent_window_ids if x != wid][:7]

    def _state(self, *, allow_capture: bool = False) -> EnvState:
        url = (
            f"windows://{self._active_title}"
            if self._active_title
            else "windows://desktop"
        )
        if not allow_capture:
            return EnvState(screenshot=b"", url=url)

        png = b""
        if self._active_pid and self._active_window_id:
            try:
                out = self._bridge.get_window_state(
                    self._active_pid,
                    self._active_window_id,
                    include_tree=False,
                    include_screenshot=True,
                )
                png = _extract_png_bytes(out)
            except Exception:
                png = b""
            # Per-window Win32 PrintWindow capture avoids capturing ATLAS or
            # overlapping windows when the user pans back to ATLAS.
            if not png:
                png = system_controls.capture_window_png_win32(self._active_window_id)

        allow_desktop_fallback = (
            self._capture_scope_name == "desktop" or not self._active_window_id
        )
        if not png and allow_desktop_fallback:
            try:
                out = self._bridge.get_desktop_state()
                png = _extract_png_bytes(out)
            except Exception:
                png = b""
            if not png:
                try:
                    png = system_controls.capture_desktop_png()
                except Exception:
                    png = b""
        return EnvState(screenshot=png, url=url)

    def current_state(self, allow_capture: bool = False) -> EnvState:
        return self._state(allow_capture=allow_capture)

    def screen_size(self) -> tuple[int, int]:
        if (
            self._capture_scope_name == "window"
            and self._active_bounds
            and self._active_bounds[2] > 0
            and self._active_bounds[3] > 0
        ):
            return (int(self._active_bounds[2]), int(self._active_bounds[3]))
        return self._bridge.get_screen_size()

    def task_context(self, task: str) -> str:
        """Return deterministic environment hints (matching installed apps & tools) for *task*."""
        import re

        words = [
            w
            for w in re.findall(r"[a-z0-9]+", (task or "").lower())
            if len(w) >= 3
            and w
            not in {
                "open",
                "launch",
                "start",
                "the",
                "app",
                "application",
                "windows",
                "desktop",
                "window",
                "please",
                "kindly",
                "with",
                "and",
                "for",
                "from",
                "into",
                "check",
                "set",
                "get",
            }
        ]
        if not words:
            return ""
        try:
            apps = self._bridge.list_apps()
        except Exception:
            return ""
        matched_names: list[str] = []
        seen: set[str] = set()
        # Try full task-ish word phrases then individual meaningful tokens
        for probe in [" ".join(words), *words]:
            for app in system_controls.match_installed_apps(probe, apps, strict=False)[:3]:
                nm = str(app.get("name") or "").strip()
                if nm and nm not in seen:
                    seen.add(nm)
                    status = " [running]" if app.get("running") else ""
                    matched_names.append(f"{nm}{status}")
        if not matched_names:
            return ""
        return (
            "[Environment Knowledge]\n"
            f"- Installed apps matching task: {', '.join(matched_names[:6])}\n"
            "- Call open_app(app_name=\"<exact name above>\") directly to launch; never scroll Program Manager desktop icons."
        )

    # ------------------------------------------------------------------
    # Accessibility-tree-first perception & element actions (ZERO VISION)
    # ------------------------------------------------------------------

    def read_page(self, max_chars: int = 4000) -> str:
        """Read open windows + active window's UIA accessibility tree (no screenshot)."""
        windows = self._bridge.list_windows(on_screen_only=True)
        win = self._ensure_target_window()

        lines: list[str] = ["Open Windows:"]
        for w in windows[:15]:
            mark = " (ACTIVE TARGET)" if w["window_id"] == self._active_window_id else ""
            state = ", minimized" if w.get("minimized") else ""
            lines.append(
                f"  - [{w['pid']}:{w['window_id']}] {w['app_name']} | {w['title']} "
                f"({int(w.get('width', 0))}x{int(w.get('height', 0))} @ "
                f"{int(w.get('x', 0))},{int(w.get('y', 0))}{state}){mark}"
            )

        if not win:
            lines.append("\nNo interactive desktop window found.")
            return "\n".join(lines)[:max_chars]

        try:
            out = self._bridge.get_window_state(
                win["pid"],
                win["window_id"],
                include_tree=True,
                include_screenshot=False,
                since=None,
            )
        except Exception as exc:
            msg = str(exc)
            if "desktop scope" in msg.lower():
                lines.append(
                    f"\nAccessibility tree read failed for {win['title']!r} ({msg})."
                )
            else:
                lines.append(
                    f"\nAccessibility tree read failed for {win['title']!r} ({type(exc).__name__}: {exc}). "
                    "If UIA cannot inspect this window, call request_vision_access(reason=...)."
                )
            return "\n".join(lines)[:max_chars]

        self._last_snapshot_id = getattr(out, "snapshot_id", None)
        self._ref_map.clear()
        self._elements_by_label.clear()

        elements = getattr(out, "elements", None) or []
        degraded = bool(getattr(out, "degraded", False))
        degraded_reason = getattr(out, "degraded_reason", None) or ""

        lines.append(f"\nActive Window: {win['title']} ({win['app_name']})")
        if elements:
            lines.append("UI Elements (use click_ref / click_element / type_into):")
            for el in elements:
                ref = f"L{el.element_index}"
                label = (el.label or "").strip()
                value = "[REDACTED PASSWORD]" if el.is_password else (el.value or "")
                actions = ",".join(el.actions or [])
                entry = {
                    "ref": ref,
                    "pid": win["pid"],
                    "window_id": win["window_id"],
                    "element_token": el.element_token,
                    "role": el.role,
                    "label": label,
                    "value": value,
                    "is_password": bool(el.is_password),
                    "actions": el.actions or [],
                    "frame": el.frame,
                }
                self._ref_map[ref] = entry
                self._elements_by_label.append(entry)
                val_part = f" value={value!r}" if value else ""
                act_part = f" [{actions}]" if actions else ""
                dis_part = " (disabled)" if el.enabled is False else ""
                lines.append(
                    f"  {ref} {el.role} {label!r}{val_part}{act_part}{dis_part}"
                )
        else:
            tree_md = (getattr(out, "tree_markdown", None) or "").strip()
            if tree_md:
                lines.append(tree_md)
            else:
                reason = degraded_reason or "no UIA elements exposed"
                lines.append(
                    f"Accessibility tree is empty/degraded ({reason}). "
                    "If UIA cannot reach the target control, call request_vision_access(reason=...) "
                    "to request user approval for screen vision fallback."
                )

        if degraded and elements:
            lines.append(
                f"\n[Note: UIA tree partially degraded ({degraded_reason}). "
                "Call request_vision_access(reason=...) only if needed controls are missing.]"
            )

        text = "\n".join(lines)
        if len(text) > max_chars:
            return text[:max_chars] + "\n... [truncated]"
        return text

    _EDITABLE_ROLES = frozenset(
        {"document", "text_area", "text_field", "edit", "rich_edit", "textbox"}
    )
    _GENERIC_EDITOR_TARGETS = frozenset(
        {"text", "editor", "document", "notepad", "input", "body", "content", "text area", "textarea", "edit", "text editor"}
    )

    def _resolve_element(self, target: str) -> Optional[dict[str, Any]]:
        needle = (target or "").strip().lower()
        if not self._elements_by_label:
            self.read_page()
        if not needle:
            editable = [
                e
                for e in self._elements_by_label
                if (e.get("role") or "").strip().lower() in self._EDITABLE_ROLES
            ]
            return editable[0] if editable else None
        exact = [
            e for e in self._elements_by_label if e["label"].strip().lower() == needle
        ]
        if exact:
            return exact[0]
        partial = [
            e for e in self._elements_by_label if needle in e["label"].strip().lower()
        ]
        if partial:
            return partial[0]
        # Match by role + label substring
        role_match = [
            e
            for e in self._elements_by_label
            if needle in f"{e['role']} {e['label']}".lower()
        ]
        if role_match:
            return role_match[0]
        # Generic editor cues or window-title fallback for text editors (e.g. Notepad)
        if needle in self._GENERIC_EDITOR_TARGETS or (
            self._active_title and needle in self._active_title.lower()
        ):
            editable = [
                e
                for e in self._elements_by_label
                if (e.get("role") or "").strip().lower() in self._EDITABLE_ROLES
            ]
            if editable:
                return editable[0]
        return None

    def click_ref(self, ref: str) -> EnvState:
        key = ref.strip().upper()
        if key not in self._ref_map:
            self.read_page()
        entry = self._ref_map.get(key)
        if not entry or not entry.get("element_token"):
            raise ValueError(
                f"Element ref {ref!r} not found or lacks an element_token. Call read_page() first."
            )
        self._bridge.click_element(
            entry["pid"], entry["window_id"], entry["element_token"]
        )
        return self._state(allow_capture=False)

    def click_element(self, target: str, fraction: float | None = None) -> EnvState:
        entry = self._resolve_element(target)
        if not entry:
            raise ValueError(
                f"No UIA element matching {target!r} found in active window. Call read_page() to inspect elements."
            )
        if entry.get("element_token") and fraction is None:
            self._bridge.click_element(
                entry["pid"], entry["window_id"], entry["element_token"]
            )
            return self._state(allow_capture=False)
        frame = entry.get("frame")
        if frame is not None:
            fx = 0.5 if fraction is None else max(0.0, min(1.0, float(fraction)))
            cx = float(frame.x) + float(frame.width) * fx
            cy = float(frame.y) + float(frame.height) * 0.5
            self._bridge.click_at(
                cx, cy, pid=entry["pid"], window_id=entry["window_id"]
            )
            return self._state(allow_capture=False)
        raise ValueError(f"Element {target!r} cannot be clicked (no token or frame).")

    def type_into(
        self,
        target: str,
        text: str,
        press_enter: bool,
        clear_before_typing: bool,
    ) -> EnvState:
        entry = self._resolve_element(target)
        if entry:
            pid, wid = entry["pid"], entry["window_id"]
            token = entry.get("element_token")
            actions_lower = [str(a).lower() for a in (entry.get("actions") or [])]
            role_lower = str(entry.get("role") or "").strip().lower()
            can_set_value = bool(token) and (
                "set_value" in actions_lower or role_lower in self._EDITABLE_ROLES
            )
            if can_set_value and clear_before_typing and hasattr(self._bridge, "set_value"):
                try:
                    self._bridge.set_value(pid, wid, token, text)
                    if press_enter:
                        self._bridge.press_key("return", pid=pid, window_id=wid)
                    return self._state(allow_capture=False)
                except Exception:
                    pass
            if token:
                self._bridge.click_element(pid, wid, token)
        elif (
            self._active_pid
            and self._active_window_id
            and (
                not (target or "").strip()
                or (target or "").strip().lower() in self._GENERIC_EDITOR_TARGETS
                or (self._active_title and (target or "").strip().lower() in self._active_title.lower())
                or "notepad" in self._active_title.lower()
            )
        ):
            pid, wid = self._active_pid, self._active_window_id
            system_controls.focus_window_win32(wid)
        else:
            raise ValueError(
                f"No UIA input matching {target!r} found. Call read_page() first."
            )
        if clear_before_typing:
            self._bridge.hotkey(["ctrl", "a"], pid=pid, window_id=wid)
            self._bridge.press_key("backspace", pid=pid, window_id=wid)
        self._bridge.type_text(text, pid=pid, window_id=wid)
        if press_enter:
            self._bridge.press_key("return", pid=pid, window_id=wid)
        return self._state(allow_capture=False)

    def set_checked(self, target: str, checked: bool = True) -> EnvState:
        entry = self._resolve_element(target)
        if not entry or not entry.get("element_token"):
            raise ValueError(f"Checkbox/toggle {target!r} not found.")
        self._bridge.click_element(
            entry["pid"], entry["window_id"], entry["element_token"]
        )
        return self._state(allow_capture=False)

    def select_option(self, target: str, value: str) -> EnvState:
        self.click_element(target)
        self.click_element(value)
        return self._state(allow_capture=False)

    # ------------------------------------------------------------------
    # Coordinate & Keyboard actions (pixel actions gated by Executor)
    # ------------------------------------------------------------------

    def open_web_browser(self) -> EnvState:
        raise NotImplementedError(
            "WindowsAutomationComputer handles desktop apps; use Browser-Executor for web pages."
        )

    def click_at(self, x: int, y: int) -> EnvState:
        self._bridge.click_at(
            x, y, pid=self._active_pid, window_id=self._active_window_id
        )
        return self._state(allow_capture=False)

    def hover_at(self, x: int, y: int) -> EnvState:
        self._bridge.move_cursor(
            x, y, pid=self._active_pid, window_id=self._active_window_id
        )
        return self._state(allow_capture=False)

    def type_text_at(
        self,
        x: int,
        y: int,
        text: str,
        press_enter: bool,
        clear_before_typing: bool,
    ) -> EnvState:
        self._bridge.click_at(
            x, y, pid=self._active_pid, window_id=self._active_window_id
        )
        if clear_before_typing:
            self._bridge.hotkey(
                ["ctrl", "a"], pid=self._active_pid, window_id=self._active_window_id
            )
            self._bridge.press_key(
                "backspace", pid=self._active_pid, window_id=self._active_window_id
            )
        self._bridge.type_text(
            text, pid=self._active_pid, window_id=self._active_window_id
        )
        if press_enter:
            self._bridge.press_key(
                "return", pid=self._active_pid, window_id=self._active_window_id
            )
        return self._state(allow_capture=False)

    def scroll_document(
        self, direction: Literal["up", "down", "left", "right"]
    ) -> EnvState:
        w, h = self.screen_size()
        self._bridge.scroll(
            w / 2,
            h / 2,
            direction,
            amount=5,
            pid=self._active_pid,
            window_id=self._active_window_id,
        )
        return self._state(allow_capture=False)

    def scroll_at(
        self,
        x: int,
        y: int,
        direction: Literal["up", "down", "left", "right"],
        magnitude: int,
    ) -> EnvState:
        lines = max(1, min(20, int(magnitude // 100) or 3))
        self._bridge.scroll(
            x,
            y,
            direction,
            amount=lines,
            pid=self._active_pid,
            window_id=self._active_window_id,
        )
        return self._state(allow_capture=False)

    def wait_5_seconds(self) -> EnvState:
        time.sleep(5)
        return self._state(allow_capture=False)

    def go_back(self) -> EnvState:
        self._bridge.hotkey(
            ["alt", "left"], pid=self._active_pid, window_id=self._active_window_id
        )
        return self._state(allow_capture=False)

    def go_forward(self) -> EnvState:
        self._bridge.hotkey(
            ["alt", "right"], pid=self._active_pid, window_id=self._active_window_id
        )
        return self._state(allow_capture=False)

    def search(self) -> EnvState:
        raise NotImplementedError("Use open_app or focus_window on Windows.")

    def navigate(self, url: str) -> EnvState:
        raise NotImplementedError("Use Browser-Executor for URL navigation.")

    def key_combination(self, keys: list[str]) -> EnvState:
        norm = [k.strip().lower() for k in keys if k.strip()]
        if len(norm) == 1:
            self._bridge.press_key(
                norm[0], pid=self._active_pid, window_id=self._active_window_id
            )
        elif norm:
            self._bridge.hotkey(
                norm, pid=self._active_pid, window_id=self._active_window_id
            )
        return self._state(allow_capture=False)

    def drag_and_drop(
        self, x: int, y: int, destination_x: int, destination_y: int
    ) -> EnvState:
        self._bridge.drag(
            x,
            y,
            destination_x,
            destination_y,
            pid=self._active_pid,
            window_id=self._active_window_id,
        )
        return self._state(allow_capture=False)

    # ------------------------------------------------------------------
    # Safe Windows Automation & System Controls tools
    # ------------------------------------------------------------------

    @staticmethod
    def _frame_failed(res: Any) -> str | None:
        if isinstance(res, dict) and res.get("ok") is False:
            return str(res.get("error") or "set_window_frame failed")
        if getattr(res, "is_error", False):
            return str(getattr(res, "text", None) or "set_window_frame returned error")
        return None

    def _verify_frame_applied(
        self, window_id: int, target: dict[str, float]
    ) -> tuple[bool, dict[str, Any] | None]:
        """Re-read window bounds to confirm the move/resize actually took effect."""
        windows = self._bridge.list_windows(on_screen_only=False)
        found = next(
            (w for w in windows if int(w.get("window_id", 0)) == int(window_id)),
            None,
        )
        if found is None:
            return False, None
        tol = max(160.0, float(target["width"]) * 0.28)
        ok = (
            abs(float(found["x"]) - float(target["x"])) <= tol
            and abs(float(found["width"]) - float(target["width"])) <= tol
        )
        return ok, found

    def _split_screen_impl(self, left_app: str, right_app: str) -> str:
        left_win = self._find_window(left_app, exclude_atlas=False)
        if not left_win:
            return f"Could not find an open window matching {left_app!r}."
        right_win = self._find_window(right_app, exclude_atlas=False)
        if not right_win:
            return f"Could not find an open window matching {right_app!r}."
        if left_win["window_id"] == right_win["window_id"]:
            return "Left and right targets resolved to the same window."

        left_frame, right_frame = system_controls.compute_split_frames()
        res_l = self._bridge.set_window_frame(
            left_win["pid"], left_win["window_id"], **left_frame
        )
        res_r = self._bridge.set_window_frame(
            right_win["pid"], right_win["window_id"], **right_frame
        )
        err_l = self._frame_failed(res_l)
        err_r = self._frame_failed(res_r)
        if err_l or err_r:
            return (
                f"Failed to arrange split-screen cleanly: "
                f"LEFT={err_l or 'ok'}, RIGHT={err_r or 'ok'}."
            )

        ok_l, actual_l = self._verify_frame_applied(left_win["window_id"], left_frame)
        ok_r, actual_r = self._verify_frame_applied(right_win["window_id"], right_frame)
        if not ok_l or not ok_r:
            l_desc = (
                f"{int(actual_l['width'])}x{int(actual_l['height'])}@{int(actual_l['x'])},{int(actual_l['y'])}"
                if actual_l
                else "missing"
            )
            r_desc = (
                f"{int(actual_r['width'])}x{int(actual_r['height'])}@{int(actual_r['x'])},{int(actual_r['y'])}"
                if actual_r
                else "missing"
            )
            return (
                f"Split-screen positioning could not be verified: "
                f"LEFT({left_win['title']!r})={l_desc}, RIGHT({right_win['title']!r})={r_desc}."
            )

        self._last_split_pair = (left_win, right_win)
        self._last_action_meta = {
            "action": "split_screen",
            "left_window_id": left_win["window_id"],
            "right_window_id": right_win["window_id"],
            "left_bounds": left_frame,
            "right_bounds": right_frame,
        }
        return (
            f"Split-screen applied: LEFT={left_win['title']!r} "
            f"({int(actual_l['width'])}x{int(actual_l['height'])} @ {int(actual_l['x'])},{int(actual_l['y'])}), "
            f"RIGHT={right_win['title']!r} "
            f"({int(actual_r['width'])}x{int(actual_r['height'])} @ {int(actual_r['x'])},{int(actual_r['y'])})."
        )

    def _swap_split_windows_impl(self) -> str:
        if self._last_split_pair is not None:
            left_win, right_win = self._last_split_pair
        else:
            # Infer left/right pair from current visible windows
            wa_x, _, wa_w, _ = system_controls.get_work_area()
            mid_x = wa_x + wa_w / 2.0
            wins = [
                w
                for w in self._bridge.list_windows(on_screen_only=True)
                if w.get("title") and w["title"] != "ATLAS" and not w.get("minimized")
            ]
            lefts = [w for w in wins if (w["x"] + w["width"] / 2.0) < mid_x]
            rights = [w for w in wins if (w["x"] + w["width"] / 2.0) >= mid_x]
            if not lefts or not rights:
                return (
                    "No active split-screen pair found to swap. "
                    "Call split_screen(left_app, right_app) first."
                )
            left_win, right_win = lefts[0], rights[0]

        left_frame, right_frame = system_controls.compute_split_frames()
        # Swap: previous right goes left, previous left goes right
        res_l = self._bridge.set_window_frame(
            right_win["pid"], right_win["window_id"], **left_frame
        )
        res_r = self._bridge.set_window_frame(
            left_win["pid"], left_win["window_id"], **right_frame
        )
        err_l = self._frame_failed(res_l)
        err_r = self._frame_failed(res_r)
        if err_l or err_r:
            return f"Failed to swap split windows: LEFT={err_l or 'ok'}, RIGHT={err_r or 'ok'}."

        ok_l, actual_l = self._verify_frame_applied(right_win["window_id"], left_frame)
        ok_r, actual_r = self._verify_frame_applied(left_win["window_id"], right_frame)
        if not ok_l or not ok_r:
            return "Swap split windows ran but resulting bounds did not match target sides."

        self._last_split_pair = (right_win, left_win)
        self._last_action_meta = {
            "action": "swap_split_windows",
            "left_window_id": right_win["window_id"],
            "right_window_id": left_win["window_id"],
            "left_bounds": left_frame,
            "right_bounds": right_frame,
        }
        return (
            f"Swapped split sides: LEFT is now {right_win['title']!r} "
            f"({int(actual_l['width'])}x{int(actual_l['height'])}), "
            f"RIGHT is now {left_win['title']!r} "
            f"({int(actual_r['width'])}x{int(actual_r['height'])})."
        )

    def extra_tools(self, executor) -> list:
        """Return safe Windows Automation & system-control tools bound to this computer."""
        comp = self

        @tool
        def list_windows() -> str:
            """List all visible open desktop windows with their PID, window_id, app name, and bounds."""
            wins = comp._bridge.list_windows(on_screen_only=False)
            if not wins:
                return "No open windows found."
            lines = ["Open Windows:"]
            for w in wins:
                state = "minimized" if w.get("minimized") else "visible"
                lines.append(
                    f"  - [{w['pid']}:{w['window_id']}] {w['app_name']} | "
                    f"{w['title']} ({int(w['width'])}x{int(w['height'])} @ "
                    f"{int(w['x'])},{int(w['y'])}, {state})"
                )
            return "\n".join(lines)

        @tool(args_schema=_ListAppsArgs)
        def list_apps(query: str = "") -> str:
            """List installed launchable Windows applications (filtered optionally by query)."""
            apps = comp._bridge.list_apps()
            q = (query or "").strip().lower()
            if q:
                apps = [
                    a
                    for a in apps
                    if q in a["name"].lower() or q in a["bundle_id"].lower()
                ]
            if not apps:
                return f"No installed apps matching {query!r}."
            lines = [f"Apps ({len(apps)}) — pass exact name to open_app(app_name=...):"]
            for a in apps[:25]:
                run_tag = ", running" if a["running"] else ""
                lines.append(f"  - {a['name']}  [kind={a['kind']}{run_tag}]")
            return "\n".join(lines)

        @tool(args_schema=_TargetWindowArgs)
        def focus_window(target: str) -> str:
            """Focus a running window and set it as the active UIA target for read_page/click_ref."""
            win = comp._find_window(target, exclude_atlas=False)
            if not win:
                return f"No window matching {target!r} found."
            comp._set_active_window(win)
            system_controls.focus_window_win32(win["window_id"])
            comp._last_action_meta = {"action": "focus_window", "window_id": win["window_id"]}
            return f"Focused window: {win['title']!r} ({win['app_name']}). Call read_page() to inspect its controls."

        @tool(args_schema=_OpenAppArgs)
        def open_app(app_name: str) -> str:
            """Launch an installed Windows application by name (e.g. 'Notepad', 'Calculator', 'Asphalt 9', 'ChatGPT')."""
            apps = comp._bridge.list_apps()
            matches = system_controls.match_installed_apps(app_name, apps, strict=False)
            if not matches:
                return f"Could not find installed app matching {app_name!r}. Call list_apps() to check exact names."
            chosen = matches[0]
            before_ids = {
                int(w["window_id"])
                for w in comp._bridge.list_windows(on_screen_only=False)
            }
            launch_path = chosen.get("launch_path") or chosen.get("bundle_id")
            launched = system_controls.launch_resolved_app(launch_path)
            time.sleep(1.2)
            after_wins = comp._bridge.list_windows(on_screen_only=False)
            new_wins = [w for w in after_wins if int(w["window_id"]) not in before_ids]
            win = (
                next(
                    (
                        w
                        for w in new_wins
                        if chosen["name"].lower() in (w.get("title") or "").lower()
                        or chosen["name"].lower() in (w.get("app_name") or "").lower()
                    ),
                    new_wins[0] if new_wins else None,
                )
                or comp._find_window(chosen["name"], exclude_atlas=True)
            )
            if win:
                comp._set_active_window(win)
                system_controls.focus_window_win32(win["window_id"])
            comp._last_action_meta = {
                "action": "open_app",
                "app_name": chosen["name"],
                "window_id": win["window_id"] if win else None,
            }
            active_note = (
                f" Active window: {win['title']!r} (if an existing document is shown and a blank document is needed, send key_combination(['control', 'n']))."
                if win
                else ""
            )
            return f"Launched {chosen['name']!r} ({launched}).{active_note}"

        @tool(args_schema=_SplitScreenArgs)
        def split_screen(left_app: str, right_app: str) -> str:
            """Arrange two open windows side-by-side in 50/50 split screen."""
            return comp._split_screen_impl(left_app, right_app)

        @tool
        def swap_split_windows() -> str:
            """Swap the left and right windows in the current split-screen layout."""
            return comp._swap_split_windows_impl()

        @tool(args_schema=_MoveWindowSideArgs)
        def move_window_side(
            target: str,
            side: Literal["left", "right", "maximize", "minimize", "restore"],
        ) -> str:
            """Move or resize a single window to left half, right half, maximize, minimize, or restore."""
            win = comp._find_window(target, exclude_atlas=False)
            if not win:
                return f"No window matching {target!r} found."
            if side in ("left", "right"):
                left_f, right_f = system_controls.compute_split_frames()
                frame = left_f if side == "left" else right_f
                res = comp._bridge.set_window_frame(
                    win["pid"], win["window_id"], **frame
                )
                err = comp._frame_failed(res)
                if err:
                    return f"Failed to move {win['title']!r} to {side} half: {err}"
                ok, actual = comp._verify_frame_applied(win["window_id"], frame)
                if not ok:
                    actual_desc = (
                        f"{int(actual['width'])}x{int(actual['height'])} @ {int(actual['x'])},{int(actual['y'])}"
                        if actual
                        else "unknown"
                    )
                    return (
                        f"Window {win['title']!r} did not resize cleanly to {side} half "
                        f"(observed {actual_desc})."
                    )
                comp._last_action_meta = {
                    "action": "move_window_side",
                    "window_id": win["window_id"],
                    "bounds": frame,
                }
                return (
                    f"Moved {win['title']!r} to {side} half "
                    f"({int(actual['width'])}x{int(actual['height'])} @ {int(actual['x'])},{int(actual['y'])})."
                )
            ok = system_controls.show_window_state_win32(win["window_id"], side)
            comp._last_action_meta = {
                "action": "move_window_side",
                "window_id": win["window_id"],
                "state": side,
            }
            return (
                f"Applied {side} to {win['title']!r}."
                if ok
                else f"Could not apply {side} to {win['title']!r}."
            )

        @tool
        def get_system_usage() -> str:
            """Inspect CPU, RAM, disk, battery, GPU, and top processes (read-only Task Manager view)."""
            data = system_controls.get_system_usage()
            comp._last_action_meta = {"action": "get_system_usage"}
            return system_controls.format_system_usage(data)

        @tool
        def get_audio_brightness() -> str:
            """Read current master speaker volume, mute state, and display brightness."""
            audio = system_controls.get_audio_status()
            bright = system_controls.get_brightness()
            parts = []
            if audio.get("available"):
                parts.append(
                    f"Volume: {audio['volume_percent']}% (muted={audio['muted']}, device={audio['device']})"
                )
            else:
                parts.append(f"Volume: unavailable ({audio.get('error')})")
            if bright.get("available"):
                parts.append(f"Brightness: {bright['brightness_percent']}%")
            else:
                parts.append(f"Brightness: unavailable ({bright.get('error')})")
            comp._last_action_meta = {"action": "get_audio_brightness"}
            return "\n".join(parts)

        @tool(args_schema=_SetVolumeArgs)
        def set_volume(
            level: Optional[int] = None, mute: Optional[bool] = None
        ) -> str:
            """Set master speaker volume (0-100) and/or mute state."""
            res = system_controls.set_volume(level=level, mute=mute)
            if not res.get("ok"):
                return f"Failed to update volume: {res.get('error')}"
            comp._last_action_meta = {
                "action": "set_volume",
                "volume_percent": res["volume_percent"],
                "muted": res["muted"],
            }
            return (
                f"Audio updated ({res['device']}): volume={res['volume_percent']}%, "
                f"muted={res['muted']}."
            )

        @tool(args_schema=_SetBrightnessArgs)
        def set_brightness(level: int) -> str:
            """Set internal display brightness percentage (0-100)."""
            res = system_controls.set_brightness(level)
            if not res.get("ok"):
                return f"Failed to set brightness: {res.get('error')}"
            comp._last_action_meta = {
                "action": "set_brightness",
                "brightness_percent": res["brightness_percent"],
            }
            return f"Display brightness set to {res['brightness_percent']}%."

        @tool(args_schema=_TakeScreenshotArgs)
        def take_screenshot(
            scope: Optional[Literal["desktop", "window"]] = None,
        ) -> str:
            """Capture a screenshot of the active target window (excluding ATLAS) or the full desktop, and save PNG to Pictures/Screenshots."""
            chosen_scope = scope or (
                comp._capture_scope_name
                if comp._capture_scope_name in ("desktop", "window")
                else "window"
            )
            png = b""
            if chosen_scope == "window" and comp._active_pid and comp._active_window_id:
                try:
                    out = comp._bridge.get_window_state(
                        comp._active_pid,
                        comp._active_window_id,
                        include_tree=False,
                        include_screenshot=True,
                    )
                    png = _extract_png_bytes(out)
                except Exception:
                    png = b""
                if not png:
                    png = system_controls.capture_window_png_win32(comp._active_window_id)
            elif chosen_scope == "desktop":
                try:
                    out = comp._bridge.get_desktop_state()
                    png = _extract_png_bytes(out)
                except Exception:
                    png = b""

            path, saved_bytes = system_controls.save_screenshot_png(png_bytes=png or None)
            comp._last_screenshot_path = path
            comp._last_action_meta = {
                "action": "take_screenshot",
                "path": path,
                "scope": chosen_scope,
            }
            b64 = base64.b64encode(saved_bytes).decode("utf-8")
            executor._publish_view(
                EnvState(screenshot=saved_bytes, url=f"file://{path}"), b64
            )
            return f"Screenshot ({chosen_scope}) saved to: {path}"

        @tool(args_schema=_InvokeMenuArgs)
        def invoke_menu(path: list[str]) -> str:
            """Invoke a native application menu path in the active window (e.g. ['File', 'New'])."""
            win = comp._ensure_target_window()
            if not win:
                return "No active window selected. Call focus_window() first."
            comp._bridge.invoke_menu(win["pid"], win["window_id"], path)
            comp._last_action_meta = {"action": "invoke_menu", "path": path}
            return f"Invoked menu {' -> '.join(path)} on {win['title']!r}."

        return [
            list_windows,
            list_apps,
            focus_window,
            open_app,
            split_screen,
            swap_split_windows,
            move_window_side,
            get_system_usage,
            get_audio_brightness,
            set_volume,
            set_brightness,
            take_screenshot,
            invoke_menu,
        ]
