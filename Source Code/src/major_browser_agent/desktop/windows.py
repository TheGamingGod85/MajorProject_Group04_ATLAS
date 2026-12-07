"""Window contexts for the desktop executor.

The driver reports top-level windows as a flat list. The executor needs more
than that list: it has to know which window it is working on, which one the
user is actually looking at, and whether a `(pid, window_id)` it still holds
points at the same window. Everything here is derived from fields the driver
really returns (`pid`, `window_id`, `title`, `app_name`, `bounds`, `minimized`,
`is_on_screen`, `z_index`, `element_token`, `frame`); nothing is guessed.

Focus can only be inferred on platforms that report `z_index`. When they do
not, `foreground()` answers None and the executor stays silent about focus
instead of pretending to know.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

DIALOG = re.compile(
    r"dialog|alert|confirm|warning|error|permission|prompt|save changes", re.I
)
MAX_NEAREST = 3
EDGE = 2  # pixel slack for a frame that starts just outside its window


@dataclass
class Space:
    """Maps between UIA screen coordinates and window-local click pixels.

    The driver reports element `frame` values in screen coordinates, while
    `click`/`scroll` take x,y in window-local screenshot pixels. Feeding one
    into the other lands the click one window-width away — the blank-area bug.
    Everything here is derived from `window_bounds` plus `screenshot_width`/
    `screenshot_height`, so a scaled screenshot still maps correctly.
    """

    ox: float = 0.0
    oy: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    width: float = 0.0
    height: float = 0.0
    bw: float = 0.0
    bh: float = 0.0

    @classmethod
    def from_structured(cls, structured: dict) -> "Space | None":
        bounds = structured.get("window_bounds")
        if not isinstance(bounds, dict):
            return None
        try:
            ox = float(bounds.get("x") or 0)
            oy = float(bounds.get("y") or 0)
            bw = float(bounds.get("width") or 0)
            bh = float(bounds.get("height") or 0)
        except (TypeError, ValueError):
            return None
        if bw <= 0 or bh <= 0:
            return None
        try:
            sw = float(structured.get("screenshot_width") or bw)
            sh = float(structured.get("screenshot_height") or bh)
        except (TypeError, ValueError):
            sw, sh = bw, bh
        return cls(ox, oy, (sw / bw) or 1.0, (sh / bh) or 1.0, sw, sh, bw, bh)

    def local(self, frame: dict) -> tuple[int, int, int, int] | None:
        """An element frame as window-local click pixels, if it is in this window.

        Some helper windows report a tiny `window_bounds` (16x16) while their
        tree describes the full-size owner, so a converted frame would be a
        click point outside the very window it is sent to — worse than no
        point at all. Such frames are unclickable rather than out of range.
        """
        if not isinstance(frame, dict):
            return None
        try:
            x = (float(frame.get("x") or 0) - self.ox) * self.sx
            y = (float(frame.get("y") or 0) - self.oy) * self.sy
            w = float(frame.get("w") or 0) * self.sx
            h = float(frame.get("h") or 0) * self.sy
        except (TypeError, ValueError):
            return None
        lx, ly = int(round(x)), int(round(y))
        if not (-EDGE <= lx <= self.width + EDGE and -EDGE <= ly <= self.height + EDGE):
            return None
        return lx, ly, int(round(w)), int(round(h))

    def screen(self, x: float, y: float) -> tuple[float, float]:
        return self.ox + x / self.sx, self.oy + y / self.sy

    def covers(self, x: float, y: float) -> bool:
        return 0 <= x <= self.width and 0 <= y <= self.height


@dataclass
class WindowRef:
    """One top-level window, identified by (pid, window_id)."""

    pid: int
    window_id: int
    title: str = ""
    app: str = ""
    minimized: bool = False
    on_screen: bool = True
    z_index: int | None = None
    bounds: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple[int, int]:
        return (self.pid, self.window_id)

    @property
    def is_dialog(self) -> bool:
        return bool(DIALOG.search(self.title or ""))

    @property
    def name(self) -> str:
        return self.title or self.app or "untitled window"

    def describe(self) -> str:
        app = f"{self.app}, " if self.app and self.app != self.title else ""
        return f"'{self.name}' ({app}pid {self.pid}, window {self.window_id})"


@dataclass
class Observation:
    """What one `get_window_state` read proved about a window."""

    snapshot_id: str
    fingerprint: int
    elements: list[dict]
    tokens: dict[str, dict]
    bounds: dict
    space: Space | None = None
    degraded: str = ""
    observed_at: float = field(default_factory=time.monotonic)
    image: tuple[str, str] | None = None  # (mime, base64)

    def fresh(self, ttl: float) -> bool:
        return (time.monotonic() - self.observed_at) <= ttl


class WindowRegistry:
    """The last `list_windows` answer, kept as stable per-window contexts."""

    def __init__(self) -> None:
        self._windows: dict[tuple[int, int], WindowRef] = {}
        self._seen: set[tuple[int, int]] = set()

    def sync(self, structured: dict, pid_filter: int = 0) -> dict:
        """Replace the window list and report which ids appeared or vanished.

        `pid_filter` keeps a pid-filtered `list_windows` answer from erasing
        every other window: only that pid's rows are replaced.
        """
        rows = structured.get("windows") or structured.get("_legacy_windows") or []
        found: dict[tuple[int, int], WindowRef] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                pid, wid = int(row.get("pid") or 0), int(row.get("window_id") or 0)
            except (TypeError, ValueError):
                continue
            if not pid or not wid:
                continue
            z = row.get("z_index")
            bounds = row.get("bounds")
            found[(pid, wid)] = WindowRef(
                pid=pid,
                window_id=wid,
                title=str(row.get("title") or ""),
                app=str(row.get("app_name") or ""),
                minimized=bool(row.get("minimized")),
                on_screen=row.get("is_on_screen") is not False,
                z_index=z if isinstance(z, int) else None,
                bounds=bounds if isinstance(bounds, dict) else {},
            )
        previous = set(self._windows)
        self._seen |= set(found)
        if pid_filter:
            self._windows = {
                key: ref for key, ref in self._windows.items() if key[0] != pid_filter
            }
            self._windows.update(found)
        else:
            self._windows = found
        current = set(self._windows)
        return {
            "opened": sorted(current - previous),
            "closed": sorted(previous - current),
        }

    def get(self, key: tuple[int, int]) -> WindowRef | None:
        return self._windows.get(key)

    def knows(self, key: tuple[int, int]) -> bool:
        """True once this id was listed, so a miss means it really went away."""
        return key in self._seen

    def known_any(self) -> bool:
        """False before the first `list_windows`, so its rows are not 'new'."""
        return bool(self._seen)

    def windows_for(self, pid: int) -> list[WindowRef]:
        return [w for w in self._windows.values() if pid and w.pid == pid]

    def matching(self, *needles: str) -> list[WindowRef]:
        wanted = [n.lower() for n in needles if n]
        return [
            w
            for w in self._windows.values()
            if any(n in f"{w.title} {w.app}".lower() for n in wanted)
        ]

    def foreground(self) -> WindowRef | None:
        """Topmost on-screen window, if the platform reports stacking order."""
        on_screen = [
            w
            for w in self._windows.values()
            if w.on_screen and not w.minimized and w.z_index is not None
        ]
        if not on_screen:
            return None
        return min(on_screen, key=lambda w: w.z_index)

    def rows(
        self, target: tuple[int, int] | None, focus: tuple[int, int] | None
    ) -> list[str]:
        """One line per window, marking the task's target and the user's focus."""
        out = []
        for w in sorted(self._windows.values(), key=lambda w: (w.pid, w.window_id)):
            flags = []
            if w.key == target:
                flags.append("TARGET")
            if w.key == focus:
                flags.append("user focus")
            if w.minimized:
                flags.append("minimized")
            if w.is_dialog:
                flags.append("dialog")
            b = w.bounds
            geometry = ""
            if b:
                geometry = (
                    f" at {b.get('x')},{b.get('y')} "
                    f"{b.get('width')}x{b.get('height')}"
                )
            out.append(
                f"pid {w.pid} window {w.window_id} '{w.name}'{geometry}"
                + (f"  ← {', '.join(flags)}" if flags else "")
            )
        return out

    def nearest(
        self, elements: list[dict], x: int, y: int, space: Space | None = None
    ) -> str:
        """Closest elements to a rejected point, in clickable window pixels."""
        scored = []
        for el in elements:
            frame = el.get("frame")
            if not isinstance(frame, dict):
                continue
            local = space.local(frame) if space is not None else None
            if space is not None and local is None:
                continue  # outside this window: not a clickable neighbour
            if local is not None:
                left, top, w, h = local
            else:
                try:
                    left = float(frame.get("x") or 0)
                    top = float(frame.get("y") or 0)
                    w = float(frame.get("w") or 0)
                    h = float(frame.get("h") or 0)
                except (TypeError, ValueError):
                    continue
            cx, cy = left + w / 2, top + h / 2
            scored.append(((cx - x) ** 2 + (cy - y) ** 2, el, int(cx), int(cy)))
        scored.sort(key=lambda row: row[0])
        lines = []
        for _, el, cx, cy in scored[:MAX_NEAREST]:
            lines.append(
                f"[{el.get('element_token') or '-'}] {el.get('role') or '?'} "
                f"{el.get('label') or el.get('value') or ''} at {cx},{cy}".strip()
            )
        return "; ".join(lines)
