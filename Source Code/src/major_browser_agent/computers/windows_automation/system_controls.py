"""Safe, read-only and fixed-toggle Windows system controls.

Strictly avoids file deletion, temp-file cleanup, arbitrary file writes, or
arbitrary shell execution. The only disk write supported here is saving an
explicit user-requested screenshot PNG to the user's Pictures/Screenshots folder.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import datetime
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import psutil


def is_windows() -> bool:
    return sys.platform == "win32"


def get_work_area() -> tuple[int, int, int, int]:
    """Return primary monitor usable work area (x, y, width, height), excluding taskbar."""
    if not is_windows():
        return (0, 0, 1920, 1040)
    rect = ctypes.wintypes.RECT()
    SPI_GETWORKAREA = 0x0030
    ok = ctypes.windll.user32.SystemParametersInfoW(
        SPI_GETWORKAREA, 0, ctypes.byref(rect), 0
    )
    if not ok:
        w = ctypes.windll.user32.GetSystemMetrics(0) or 1920
        h = ctypes.windll.user32.GetSystemMetrics(1) or 1080
        return (0, 0, w, h)
    return (
        int(rect.left),
        int(rect.top),
        max(100, int(rect.right - rect.left)),
        max(100, int(rect.bottom - rect.top)),
    )


def compute_split_frames(
    work_area: tuple[int, int, int, int] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute exact 50/50 left and right window frames inside the usable work area."""
    x, y, w, h = work_area or get_work_area()
    half_w = w // 2
    left = {"x": float(x), "y": float(y), "width": float(half_w), "height": float(h)}
    right = {
        "x": float(x + half_w),
        "y": float(y),
        "width": float(w - half_w),
        "height": float(h),
    }
    return left, right


def enum_visible_windows_win32() -> list[dict[str, Any]]:
    """Lightweight Win32 fallback to enumerate visible top-level titled windows."""
    if not is_windows():
        return []
    user32 = ctypes.windll.user32
    results: list[dict[str, Any]] = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(
        ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p
    )

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True
        pid = ctypes.wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        rect = ctypes.wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        app_name = ""
        try:
            app_name = psutil.Process(pid.value).name()
        except Exception:
            pass
        results.append(
            {
                "window_id": int(hwnd),
                "pid": int(pid.value),
                "app_name": app_name,
                "title": title,
                "x": float(rect.left),
                "y": float(rect.top),
                "width": float(max(0, rect.right - rect.left)),
                "height": float(max(0, rect.bottom - rect.top)),
                "minimized": bool(user32.IsIconic(hwnd)),
                "is_on_screen": not bool(user32.IsIconic(hwnd)),
            }
        )
        return True

    user32.EnumWindows(WNDENUMPROC(_callback), 0)
    return results


def _run_with_per_monitor_dpi(fn: Callable[[], Any]) -> Any:
    """Temporarily switch thread DPI awareness to Per-Monitor V2 for accurate Win32 layout."""
    if not is_windows():
        return fn()
    user32 = ctypes.windll.user32
    set_ctx = getattr(user32, "SetThreadDpiAwarenessContext", None)
    if set_ctx is None:
        return fn()
    try:
        set_ctx.argtypes = [ctypes.c_void_p]
        set_ctx.restype = ctypes.c_void_p
        prev = set_ctx(ctypes.c_void_p(-4))  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
    except Exception:
        return fn()
    try:
        return fn()
    finally:
        if prev:
            try:
                set_ctx(prev)
            except Exception:
                pass


def restore_if_iconic_or_zoomed_win32(hwnd: int) -> bool:
    """Restore a Win32 window if minimized OR maximized so SetWindowPos can resize it."""
    if not is_windows() or not hwnd:
        return False
    user32 = ctypes.windll.user32
    SW_RESTORE = 9
    h = int(hwnd)
    if user32.IsIconic(h) or user32.IsZoomed(h):
        user32.ShowWindow(h, SW_RESTORE)
        time.sleep(0.05)
        return True
    return False


def get_window_rect_win32(hwnd: int) -> tuple[float, float, float, float] | None:
    """Return (x, y, width, height) in current process DPI coordinates, or None."""
    if not is_windows() or not hwnd:
        return None
    rect = ctypes.wintypes.RECT()
    if not ctypes.windll.user32.GetWindowRect(int(hwnd), ctypes.byref(rect)):
        return None
    return (
        float(rect.left),
        float(rect.top),
        float(max(0, rect.right - rect.left)),
        float(max(0, rect.bottom - rect.top)),
    )


def _monitor_work_area_aware(hwnd: int) -> tuple[int, int, int, int]:
    """Return the Per-Monitor-V2 rcWork for *hwnd*'s monitor."""
    class _MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", ctypes.wintypes.DWORD),
            ("rcMonitor", ctypes.wintypes.RECT),
            ("rcWork", ctypes.wintypes.RECT),
            ("dwFlags", ctypes.wintypes.DWORD),
        ]

    user32 = ctypes.windll.user32
    MONITOR_DEFAULTTONEAREST = 2
    mon = user32.MonitorFromWindow(int(hwnd), MONITOR_DEFAULTTONEAREST)
    if mon:
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if user32.GetMonitorInfoW(mon, ctypes.byref(mi)):
            r = mi.rcWork
            return (
                int(r.left),
                int(r.top),
                max(100, int(r.right - r.left)),
                max(100, int(r.bottom - r.top)),
            )
    return get_work_area()


def set_window_frame_win32(
    hwnd: int, x: float, y: float, width: float, height: float
) -> bool:
    """Restore (un-minimize & un-maximize), DPI-align, raise, and resize a Win32 window."""
    if not is_windows() or not hwnd:
        return False
    h = int(hwnd)
    unaware_x, unaware_y, unaware_w, unaware_h = get_work_area()
    restore_if_iconic_or_zoomed_win32(h)

    def _apply() -> bool:
        user32 = ctypes.windll.user32
        aware_x, aware_y, aware_w, aware_h = _monitor_work_area_aware(h)
        sx = (aware_w / unaware_w) if unaware_w > 0 else 1.0
        sy = (aware_h / unaware_h) if unaware_h > 0 else 1.0
        px = int(round(aware_x + (float(x) - unaware_x) * sx))
        py = int(round(aware_y + (float(y) - unaware_y) * sy))
        pw = max(100, int(round(float(width) * sx)))
        ph = max(100, int(round(float(height) * sy)))
        SWP_SHOWWINDOW = 0x0040
        SWP_NOACTIVATE = 0x0010
        HWND_TOP = 0
        ok = bool(
            user32.SetWindowPos(
                h, HWND_TOP, px, py, pw, ph, SWP_SHOWWINDOW | SWP_NOACTIVATE
            )
        )
        return ok

    return bool(_run_with_per_monitor_dpi(_apply))


def focus_window_win32(hwnd: int) -> bool:
    """Restore if minimized and bring a Win32 window to the foreground."""
    if not is_windows() or not hwnd:
        return False
    user32 = ctypes.windll.user32
    SW_RESTORE = 9
    h = int(hwnd)
    if user32.IsIconic(h):
        user32.ShowWindow(h, SW_RESTORE)
    try:
        user32.BringWindowToTop(h)
    except Exception:
        pass
    return bool(user32.SetForegroundWindow(h))


def show_window_state_win32(hwnd: int, state: str) -> bool:
    """Minimize, maximize, or restore a Win32 window."""
    if not is_windows() or not hwnd:
        return False
    mapping = {"minimize": 6, "maximize": 3, "restore": 9}
    cmd = mapping.get(state.lower())
    if cmd is None:
        return False
    return bool(ctypes.windll.user32.ShowWindow(int(hwnd), cmd))


def get_system_usage() -> dict[str, Any]:
    """Read-only snapshot of CPU, RAM, disk, battery, GPU (if NVIDIA), and top processes."""
    cpu_percent = psutil.cpu_percent(interval=0.15)
    vm = psutil.virtual_memory()
    disks: list[dict[str, Any]] = []
    for part in psutil.disk_partitions(all=False):
        try:
            usage = psutil.disk_usage(part.mountpoint)
            disks.append(
                {
                    "drive": part.mountpoint,
                    "used_gb": round(usage.used / (1024**3), 1),
                    "total_gb": round(usage.total / (1024**3), 1),
                    "percent": round(usage.percent, 1),
                }
            )
        except OSError:
            continue

    battery_info: dict[str, Any] | None = None
    try:
        bat = psutil.sensors_battery()
        if bat is not None:
            battery_info = {
                "percent": round(bat.percent, 1),
                "plugged_in": bool(bat.power_plugged),
                "secs_left": bat.secsleft if bat.secsleft not in (-1, -2) else None,
            }
    except Exception:
        battery_info = None

    procs: list[dict[str, Any]] = []
    for p in psutil.process_iter(["pid", "name", "cpu_percent", "memory_info"]):
        try:
            info = p.info
            mem_mb = (
                round(info["memory_info"].rss / (1024**2), 1)
                if info.get("memory_info")
                else 0.0
            )
            procs.append(
                {
                    "pid": info["pid"],
                    "name": info.get("name") or "",
                    "cpu_percent": round(info.get("cpu_percent") or 0.0, 1),
                    "memory_mb": mem_mb,
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    top_by_mem = sorted(procs, key=lambda x: x["memory_mb"], reverse=True)[:8]

    gpu_info: list[str] = []
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            res = subprocess.run(
                [
                    nvsmi,
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0 and res.stdout.strip():
                gpu_info = [line.strip() for line in res.stdout.strip().splitlines()]
        except Exception:
            pass

    return {
        "cpu_percent": round(cpu_percent, 1),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "memory_used_gb": round(vm.used / (1024**3), 2),
        "memory_total_gb": round(vm.total / (1024**3), 2),
        "memory_percent": round(vm.percent, 1),
        "disks": disks,
        "battery": battery_info,
        "gpu": gpu_info,
        "top_processes_by_memory": top_by_mem,
    }


def format_system_usage(data: dict[str, Any]) -> str:
    """Format system usage dict cleanly for LLM and human consumption."""
    lines = [
        f"CPU: {data['cpu_percent']}% ({data['cpu_cores_logical']} logical cores)",
        f"RAM: {data['memory_used_gb']} / {data['memory_total_gb']} GB ({data['memory_percent']}%)",
    ]
    if data.get("battery"):
        b = data["battery"]
        plug = "plugged in" if b["plugged_in"] else "on battery"
        lines.append(f"Battery: {b['percent']}% ({plug})")
    if data.get("gpu"):
        lines.append("GPU: " + " | ".join(data["gpu"]))
    if data.get("disks"):
        disk_str = ", ".join(
            f"{d['drive']} {d['used_gb']}/{d['total_gb']} GB ({d['percent']}%)"
            for d in data["disks"]
        )
        lines.append(f"Disks: {disk_str}")
    if data.get("top_processes_by_memory"):
        lines.append("Top processes (RAM):")
        for p in data["top_processes_by_memory"]:
            lines.append(
                f"  - {p['name']} (PID {p['pid']}): {p['memory_mb']} MB, CPU {p['cpu_percent']}%"
            )
    return "\n".join(lines)


def _with_com(fn: Callable[[], Any]) -> Any:
    """Run a COM operation with CoInitialize/CoUninitialize on the current worker thread."""
    if not is_windows():
        raise RuntimeError("Windows COM is only available on Windows.")
    import comtypes

    comtypes.CoInitialize()
    try:
        return fn()
    finally:
        try:
            comtypes.CoUninitialize()
        except Exception:
            pass


def get_audio_status() -> dict[str, Any]:
    """Read current Windows master volume (0-100) and mute state via pycaw."""
    if not is_windows():
        return {"available": False, "error": "Windows only"}

    def _read():
        from pycaw.pycaw import AudioUtilities

        speakers = AudioUtilities.GetSpeakers()
        ev = speakers.EndpointVolume
        vol = round(float(ev.GetMasterVolumeLevelScalar()) * 100)
        muted = bool(ev.GetMute())
        return {
            "available": True,
            "device": getattr(speakers, "FriendlyName", "Default Speakers"),
            "volume_percent": vol,
            "muted": muted,
        }

    try:
        return _with_com(_read)
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def set_volume(level: Optional[int] = None, mute: Optional[bool] = None) -> dict[str, Any]:
    """Set Windows master volume (0-100) and/or mute state via pycaw."""
    if not is_windows():
        return {"ok": False, "error": "Windows only"}

    def _write():
        from pycaw.pycaw import AudioUtilities

        speakers = AudioUtilities.GetSpeakers()
        ev = speakers.EndpointVolume
        if level is not None:
            clamped = max(0, min(100, int(level)))
            ev.SetMasterVolumeLevelScalar(clamped / 100.0, None)
        if mute is not None:
            ev.SetMute(1 if mute else 0, None)
        return {
            "ok": True,
            "device": getattr(speakers, "FriendlyName", "Default Speakers"),
            "volume_percent": round(float(ev.GetMasterVolumeLevelScalar()) * 100),
            "muted": bool(ev.GetMute()),
        }

    try:
        return _with_com(_write)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def get_brightness() -> dict[str, Any]:
    """Read internal display brightness (0-100) via WMI."""
    if not is_windows():
        return {"available": False, "error": "Windows only"}

    def _read():
        import wmi

        client = wmi.WMI(namespace="wmi")
        monitors = client.WmiMonitorBrightness()
        if not monitors:
            return {
                "available": False,
                "error": "No WMI-controllable display found (common on external desktop monitors).",
            }
        return {
            "available": True,
            "brightness_percent": int(monitors[0].CurrentBrightness),
        }

    try:
        return _with_com(_read)
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def set_brightness(level: int) -> dict[str, Any]:
    """Set internal display brightness (0-100) via WMI."""
    if not is_windows():
        return {"ok": False, "error": "Windows only"}
    clamped = max(0, min(100, int(level)))

    def _write():
        import wmi

        client = wmi.WMI(namespace="wmi")
        methods = client.WmiMonitorBrightnessMethods()
        if not methods:
            return {
                "ok": False,
                "error": "Display does not expose WMI brightness control (external desktop monitors often require physical OSD or DDC/CI).",
            }
        methods[0].WmiSetBrightness(clamped, 0)
        monitors = client.WmiMonitorBrightness()
        actual = int(monitors[0].CurrentBrightness) if monitors else clamped
        return {"ok": True, "brightness_percent": actual}

    try:
        return _with_com(_write)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def launch_resolved_app(launch_path: str) -> str:
    """Launch an app resolved from cua_driver.list_apps() without shell=True."""
    target = (launch_path or "").strip()
    if not target:
        raise ValueError("Empty launch_path")
    if target.lower().startswith("shell:"):
        subprocess.Popen(["explorer.exe", target], stdin=subprocess.DEVNULL)
        return target
    # Strip surrounding quotes if present on desktop shortcut launch_path
    if target.startswith('"'):
        end = target.find('"', 1)
        if end != -1:
            exe = target[1:end]
            rest = target[end + 1 :].strip().split()
            subprocess.Popen([exe, *rest], stdin=subprocess.DEVNULL)
            return exe
    parts = target.split()
    if os.path.exists(target):
        subprocess.Popen([target], stdin=subprocess.DEVNULL)
        return target
    subprocess.Popen(parts, stdin=subprocess.DEVNULL)
    return parts[0]


def default_screenshot_dir() -> Path:
    """Return Pictures/Screenshots (or Pictures) without touching arbitrary paths."""
    home = Path.home()
    pictures = home / "Pictures" / "Screenshots"
    if (home / "Pictures").exists():
        return pictures
    return home / "ATLAS_Screenshots"


def capture_desktop_png() -> bytes:
    """Capture the primary desktop monitor cleanly via mss."""
    import mss
    import mss.tools

    with mss.mss() as sct:
        mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        shot = sct.grab(mon)
        return mss.tools.to_png(shot.rgb, shot.size)


def capture_window_png_win32(hwnd: int) -> bytes:
    """Capture only *hwnd* (excluding overlapping windows like ATLAS) via PrintWindow."""
    if not is_windows() or not hwnd:
        return b""
    h = int(hwnd)
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    if not user32.IsWindow(h) or user32.IsIconic(h):
        return b""

    def _grab() -> bytes:
        import mss.tools

        rect = ctypes.wintypes.RECT()
        if not user32.GetWindowRect(h, ctypes.byref(rect)):
            return b""
        w = int(rect.right - rect.left)
        h_px = int(rect.bottom - rect.top)
        if w <= 0 or h_px <= 0:
            return b""

        hwnd_dc = user32.GetWindowDC(h)
        if not hwnd_dc:
            return b""
        mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
        bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h_px)
        old_obj = gdi32.SelectObject(mem_dc, bmp)
        try:
            PW_RENDERFULLCONTENT = 2
            ok = user32.PrintWindow(h, mem_dc, PW_RENDERFULLCONTENT)
            if not ok:
                ok = user32.PrintWindow(h, mem_dc, 0)
            if not ok:
                return b""

            class _BITMAPINFOHEADER(ctypes.Structure):
                _fields_ = [
                    ("biSize", ctypes.wintypes.DWORD),
                    ("biWidth", ctypes.wintypes.LONG),
                    ("biHeight", ctypes.wintypes.LONG),
                    ("biPlanes", ctypes.wintypes.WORD),
                    ("biBitCount", ctypes.wintypes.WORD),
                    ("biCompression", ctypes.wintypes.DWORD),
                    ("biSizeImage", ctypes.wintypes.DWORD),
                    ("biXPelsPerMeter", ctypes.wintypes.LONG),
                    ("biYPelsPerMeter", ctypes.wintypes.LONG),
                    ("biClrUsed", ctypes.wintypes.DWORD),
                    ("biClrImportant", ctypes.wintypes.DWORD),
                ]

            bmi = _BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.biWidth = w
            bmi.biHeight = -h_px
            bmi.biPlanes = 1
            bmi.biBitCount = 24
            bmi.biCompression = 0  # BI_RGB
            stride = (w * 3 + 3) & ~3
            buf = ctypes.create_string_buffer(stride * h_px)
            lines = gdi32.GetDIBits(mem_dc, bmp, 0, h_px, buf, ctypes.byref(bmi), 0)
            if lines != h_px:
                return b""
            raw = buf.raw
            rgb = bytearray(w * h_px * 3)
            for row in range(h_px):
                src_off = row * stride
                dst_off = row * w * 3
                row_bytes = raw[src_off : src_off + w * 3]
                rgb[dst_off : dst_off + w * 3 : 3] = row_bytes[2::3]
                rgb[dst_off + 1 : dst_off + w * 3 : 3] = row_bytes[1::3]
                rgb[dst_off + 2 : dst_off + w * 3 : 3] = row_bytes[0::3]
            return mss.tools.to_png(bytes(rgb), (w, h_px))
        finally:
            gdi32.SelectObject(mem_dc, old_obj)
            gdi32.DeleteObject(bmp)
            gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(h, hwnd_dc)

    try:
        return _run_with_per_monitor_dpi(_grab) or b""
    except Exception:
        return b""


def save_screenshot_png(
    png_bytes: bytes | None = None,
    save_dir: Path | None = None,
    prefix: str = "atlas_screenshot",
) -> tuple[str, bytes]:
    """Capture desktop with mss if png_bytes not provided, and save PNG to Pictures/Screenshots."""
    data = png_bytes or capture_desktop_png()

    out_dir = save_dir or default_screenshot_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{prefix}_{stamp}.png"
    out_path.write_bytes(data)
    return str(out_path), data


_APPS_CACHE_LOCK = threading.Lock()
_APPS_CACHE_STATE: dict[str, Any] = {"ts": 0.0, "apps": []}
_APPS_CACHE_TTL_SEC = 60.0


def list_installed_apps_cached(*, force_refresh: bool = False) -> list[dict[str, Any]]:
    """Return installed launchable Windows apps via Get-StartApps, cached cleanly off-process."""
    if not is_windows():
        return []
    now = time.monotonic()
    with _APPS_CACHE_LOCK:
        cached = _APPS_CACHE_STATE["apps"]
        if not force_refresh and cached and (now - _APPS_CACHE_STATE["ts"]) < _APPS_CACHE_TTL_SEC:
            return cached

    apps: list[dict[str, Any]] = []
    try:
        import json

        res = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-StartApps | ConvertTo-Json -Compress",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            rows = json.loads(res.stdout)
            if isinstance(rows, dict):
                rows = [rows]
            for r in rows or []:
                if not isinstance(r, dict):
                    continue
                name = str(r.get("Name") or "").strip()
                app_id = str(r.get("AppID") or "").strip()
                if not name:
                    continue
                apps.append(
                    {
                        "name": name,
                        "pid": 0,
                        "running": False,
                        "bundle_id": app_id,
                        "launch_path": f"shell:appsFolder\\{app_id}" if app_id else "",
                        "kind": "uwp" if "!" in app_id else "desktop",
                    }
                )
    except Exception:
        apps = []

    if apps:
        with _APPS_CACHE_LOCK:
            _APPS_CACHE_STATE["ts"] = time.monotonic()
            _APPS_CACHE_STATE["apps"] = apps
    return apps


def _app_id_segments(bundle_id: str, launch_path: str) -> set[str]:
    """Extract compact alphanumeric identifiers from UWP package/entry or .exe stem."""
    segs: set[str] = set()
    bundle = (bundle_id or "").strip().lower()
    launch = (launch_path or "").strip().lower()

    pkg = bundle.split("_", 1)[0]
    if "." in pkg and "\\" not in pkg and "/" not in pkg:
        # UWP identity like "A278AB0D.Asphalt9_..." -> product suffix "asphalt9"
        product = pkg.split(".", 1)[1]
        comp = re.sub(r"[^a-z0-9]+", "", product)
        if comp:
            segs.add(comp)

    if "!" in launch:
        entry = launch.rsplit("!", 1)[-1]
        comp = re.sub(r"[^a-z0-9]+", "", entry)
        if comp and comp != "app":
            segs.add(comp)

    if launch and not launch.startswith("shell:"):
        stem = Path(launch.strip('"').split()[0]).stem
        comp = re.sub(r"[^a-z0-9]+", "", stem)
        if comp:
            segs.add(comp)

    return segs


_APP_NOISE_SUFFIX_RE = re.compile(
    r"(?:\s*\((?:desktop|uwp|store|system|x64|x86)\)|\s+(?:app|application|program))$",
    re.IGNORECASE,
)
_VENDOR_PREFIX_RE = re.compile(
    r"^(?:microsoft|ms|windows|google|adobe|apple)\s+",
    re.IGNORECASE,
)


def _normalize_app_query(raw: str) -> tuple[str, str]:
    """Return (full_normalized_query, vendor_and_suffix_stripped_query)."""
    q_norm = re.sub(r"[™®©]", "", (raw or "").strip().lower())
    q_norm = _APP_NOISE_SUFFIX_RE.sub("", q_norm).strip()
    q_norm = re.sub(r"\s+", " ", q_norm).strip()
    stripped = _VENDOR_PREFIX_RE.sub("", q_norm).strip()
    return q_norm, (stripped or q_norm)


def match_installed_apps(
    query: str,
    apps: list[dict[str, Any]],
    *,
    strict: bool = False,
) -> list[dict[str, Any]]:
    """Rank installed Windows apps matching *query*.

    When ``strict=True`` (used by intent routing), single-word queries only match
    exact app names or product/exe stems so ``google`` never matches ``Google Chrome``
    and ``openai`` never matches ``ChatGPT``.
    """
    q_norm, q_stripped = _normalize_app_query(query)
    q_compact = re.sub(r"[^a-z0-9]+", "", q_norm)
    qs_compact = re.sub(r"[^a-z0-9]+", "", q_stripped)
    q_tokens = [t for t in re.split(r"[^a-z0-9]+", q_norm) if t]
    qs_tokens = [t for t in re.split(r"[^a-z0-9]+", q_stripped) if t]
    if not q_compact:
        return []

    scored: list[tuple[int, int, dict[str, Any]]] = []
    for app in apps:
        name_raw = str(app.get("name") or "")
        name_norm = re.sub(r"[™®©]", "", name_raw.strip().lower())
        name_norm = re.sub(r"\s+", " ", name_norm).strip()
        name_stripped = _VENDOR_PREFIX_RE.sub("", name_norm).strip() or name_norm
        name_compact = re.sub(r"[^a-z0-9]+", "", name_norm)
        ns_compact = re.sub(r"[^a-z0-9]+", "", name_stripped)
        name_tokens = [t for t in re.split(r"[^a-z0-9]+", name_norm) if t]

        bundle_id = str(app.get("bundle_id") or "")
        launch_path = str(app.get("launch_path") or "")
        id_segs = _app_id_segments(bundle_id, launch_path)

        score = 0
        if name_norm == q_norm or name_compact == q_compact:
            score = 100
        elif (
            (
                q_stripped != q_norm
                and (name_norm == q_stripped or name_compact == qs_compact)
            )
            or (
                name_stripped != name_norm
                and (name_stripped == q_stripped or ns_compact == qs_compact)
            )
        ):
            score = 95
        elif q_compact in id_segs or (qs_compact and qs_compact in id_segs):
            score = 90
        elif len(q_tokens) >= 2 and set(q_tokens).issubset(name_tokens):
            score = 80
        elif not strict:
            if (
                name_tokens
                and len(name_compact) >= 3
                and set(name_tokens).issubset(set(q_tokens) | set(qs_tokens))
            ):
                score = 75
            elif q_stripped and q_stripped in name_norm:
                score = 70
            elif qs_compact and (
                qs_compact in name_compact or any(qs_compact in s for s in id_segs)
            ):
                score = 60
            elif qs_tokens and all(
                t in name_tokens or any(t in s for s in id_segs) for t in qs_tokens
            ):
                score = 50

        if score > 0:
            # Prefer shorter/cleaner names and running instances on ties
            scored.append((score, 1 if app.get("running") else 0, app))

    scored.sort(key=lambda item: (item[0], item[1], -len(str(item[2].get("name") or ""))), reverse=True)
    return [item[2] for item in scored]
