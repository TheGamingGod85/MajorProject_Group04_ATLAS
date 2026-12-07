"""What the desktop session actually is, and which delivery shapes it allows.

Cua Driver proves capabilities per platform, not per operating system: a Linux
X11 session can post synthetic input to an unfocused window, a native Wayland
session generally cannot, and KDE/KWin's helper is read-only. Guessing here
would turn a platform limit into a driver error the model cannot act on, so the
executor asks this module first and refuses with the reason.

Detected from environment variables only (`XDG_SESSION_TYPE`,
`XDG_CURRENT_DESKTOP`, `WAYLAND_DISPLAY`, `DISPLAY`,
`CUA_DRIVER_RS_ENABLE_WAYLAND`) — no probing, no subprocess, so it is cheap and
testable. Source: cua.ai/docs/cua-driver/concepts/platform-support.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

#: Compositors whose Cua helper cannot drive a target window at all.
_KDE = {"kde", "plasma", "plasmawayland"}


@dataclass(frozen=True)
class DesktopProfile:
    """One host's desktop session and the interaction it supports."""

    platform: str = "other"
    session_type: str = "unknown"
    desktop: str = ""
    native_wayland: bool = False
    #: AT-SPI element actions (`element_token`) reach a window the user is not
    #: looking at.
    semantic_background: bool = False
    #: Target-addressed raw input (click/type at x,y in a background window).
    raw_background: bool = False
    #: `bring_to_front` / `set_window_frame` can raise the target window.
    activation: bool = False
    available: bool = False
    #: Why a shape above is unavailable. Empty when nothing is limited.
    reason: str = ""

    def as_text(self) -> str:
        """Plain-text brief for the executor prompt."""
        if not self.available:
            return (
                f"Desktop session: none ({self.reason}). Native desktop control "
                "is unavailable; report that instead of attempting an action."
            )
        lines = [
            f"Desktop session: {self.platform} / {self.session_type}"
            + (f" / {self.desktop}" if self.desktop else ""),
            f"Semantic background actions (element_token): "
            f"{'yes' if self.semantic_background else 'no'}",
            f"Raw background input (x,y on a window the user is not focused on): "
            f"{'yes' if self.raw_background else 'no'}",
            f"Foreground escalation (briefly focus the window): "
            f"{'yes' if self.activation else 'no'}",
        ]
        if self.reason:
            lines.append(f"Limit: {self.reason}")
        return "\n".join(lines)


def _desktop_name(env: dict[str, str]) -> str:
    """Normalise `XDG_CURRENT_DESKTOP`-style values to one token."""
    raw = (
        env.get("XDG_CURRENT_DESKTOP")
        or env.get("XDG_SESSION_DESKTOP")
        or env.get("DESKTOP_SESSION")
        or ""
    )
    tokens = [t.strip().lower() for t in raw.replace(",", ":").split(":") if t.strip()]
    for known in ("kde", "plasma", "gnome", "unity", "sway", "hyprland", "xfce",
                  "cinnamon", "mate", "lxqt"):
        if known in tokens:
            return "kde" if known in _KDE else known
    return tokens[0] if tokens else ""


def detect(
    env: dict[str, str] | None = None,
    platform: str | None = None,
) -> DesktopProfile:
    """Describe the session. Never raises; `available=False` when there is none."""
    env = dict(os.environ if env is None else env)
    platform = platform or sys.platform

    if platform.startswith("win"):
        return DesktopProfile(
            platform="windows",
            session_type="native",
            available=True,
            semantic_background=True,
            raw_background=True,
            activation=True,
        )
    if platform == "darwin":
        return DesktopProfile(
            platform="macos",
            session_type="native",
            available=True,
            semantic_background=True,
            raw_background=True,
            activation=True,
        )

    desktop = _desktop_name(env)
    wayland = env.get("XDG_SESSION_TYPE", "").lower() == "wayland" or bool(
        env.get("WAYLAND_DISPLAY")
    )
    native = wayland and env.get("CUA_DRIVER_RS_ENABLE_WAYLAND", "") == "1"

    if wayland:
        if not native:
            return DesktopProfile(
                platform="linux",
                session_type="xwayland",
                desktop=desktop,
                semantic_background=True,
                raw_background=True,
                activation=True,
                available=True,
                reason=(
                    "Wayland compositor without CUA_DRIVER_RS_ENABLE_WAYLAND=1: "
                    "the driver uses XWayland routes, so only applications with a "
                    "real X11 window are reachable."
                ),
            )
        if desktop in _KDE:
            return DesktopProfile(
                platform="linux",
                session_type="wayland",
                desktop=desktop,
                native_wayland=True,
                semantic_background=True,
                raw_background=False,
                activation=False,
                available=True,
                reason=(
                    "KDE/KWin Wayland: the Cua helper is read-only, so raw "
                    "target-addressed input and window activation refuse. Use "
                    "element_token (accessibility) actions only."
                ),
            )
        return DesktopProfile(
            platform="linux",
            session_type="wayland",
            desktop=desktop,
            native_wayland=True,
            semantic_background=True,
            raw_background=False,
            activation=True,
            available=True,
            reason=(
                "Native Wayland cannot send raw input to an unfocused window. "
                "Use element_token (accessibility) actions, or foreground=true to "
                "briefly focus the window (the user is asked first)."
            ),
        )

    if env.get("DISPLAY"):
        return DesktopProfile(
            platform="linux",
            session_type="x11",
            desktop=desktop,
            semantic_background=True,
            raw_background=True,
            activation=True,
            available=True,
            reason="X11 background delivery depends on the app's toolkit; the "
            "driver refuses (background_unavailable) when it cannot post events.",
        )

    return DesktopProfile(
        platform="linux",
        session_type="headless",
        desktop=desktop,
        available=False,
        reason="no DISPLAY or WAYLAND_DISPLAY — this is a headless session",
    )
