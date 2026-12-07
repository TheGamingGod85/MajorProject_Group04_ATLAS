"""Desktop session detection: what a host can and cannot do.

These pin the platform table in `cua.ai/docs/cua-driver/concepts/platform-support`
because the executor refuses actions from it — a wrong row would either block a
working action or promise one the driver cannot deliver.
"""

from __future__ import annotations

from major_browser_agent.desktop.profile import detect


def test_windows_and_macos_are_fully_available():
    for platform in ("win32", "darwin"):
        profile = detect({}, platform)
        assert profile.available
        assert profile.semantic_background and profile.raw_background
        assert profile.activation
        assert not profile.native_wayland
        assert profile.reason == ""


def test_x11_allows_raw_background_input():
    profile = detect(
        {
            "DISPLAY": ":0",
            "XDG_SESSION_TYPE": "x11",
            "XDG_CURRENT_DESKTOP": "XFCE",
        },
        "linux",
    )
    assert profile.available
    assert profile.session_type == "x11"
    assert profile.desktop == "xfce"
    assert profile.semantic_background and profile.raw_background
    assert profile.activation


def test_wayland_without_the_opt_in_falls_back_to_xwayland():
    profile = detect(
        {
            "DISPLAY": ":0",
            "WAYLAND_DISPLAY": "wayland-0",
            "XDG_SESSION_TYPE": "wayland",
            "XDG_CURRENT_DESKTOP": "KDE",
        },
        "linux",
    )
    assert profile.available
    assert profile.session_type == "xwayland"
    assert not profile.native_wayland
    assert profile.raw_background
    assert "CUA_DRIVER_RS_ENABLE_WAYLAND" in profile.reason


def test_kde_native_wayland_is_semantic_only_and_cannot_activate():
    profile = detect(
        {
            "WAYLAND_DISPLAY": "wayland-0",
            "XDG_SESSION_TYPE": "wayland",
            "XDG_CURRENT_DESKTOP": "KDE",
            "CUA_DRIVER_RS_ENABLE_WAYLAND": "1",
        },
        "linux",
    )
    assert profile.available
    assert profile.session_type == "wayland"
    assert profile.desktop == "kde"
    assert profile.native_wayland
    assert profile.semantic_background
    assert not profile.raw_background
    assert not profile.activation
    assert "KDE/KWin" in profile.reason


def test_gnome_native_wayland_keeps_foreground_activation():
    profile = detect(
        {
            "WAYLAND_DISPLAY": "wayland-0",
            "XDG_SESSION_TYPE": "wayland",
            "XDG_CURRENT_DESKTOP": "GNOME",
            "CUA_DRIVER_RS_ENABLE_WAYLAND": "1",
        },
        "linux",
    )
    assert profile.native_wayland
    assert not profile.raw_background
    assert profile.activation


def test_plasma_session_name_is_treated_as_kde():
    profile = detect(
        {
            "WAYLAND_DISPLAY": "wayland-0",
            "XDG_SESSION_TYPE": "wayland",
            "XDG_SESSION_DESKTOP": "plasma",
            "CUA_DRIVER_RS_ENABLE_WAYLAND": "1",
        },
        "linux",
    )
    assert profile.desktop == "kde"
    assert not profile.activation


def test_headless_is_unavailable_with_a_reason():
    profile = detect({}, "linux")
    assert not profile.available
    assert "headless" in profile.reason
    assert "unavailable" in profile.as_text().lower()
