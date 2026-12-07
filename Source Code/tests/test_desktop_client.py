"""CuaClient lifecycle: one driver process, reused, stopped deterministically.

The real binary is exercised only when `CUA_DRIVER_SMOKE=1`, because most CI
hosts have no desktop session.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from major_browser_agent.desktop.client import CuaClient

SERVER = Path(__file__).with_name("fake_cua_server.py")


def _lines(markers: Path) -> list[str]:
    try:
        return markers.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []


def _wait_for(markers: Path, token: str, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(line.startswith(token) for line in _lines(markers)):
            return True
        time.sleep(0.05)
    return False


def test_one_driver_process_is_reused_then_stopped(tmp_path):
    markers = tmp_path / "server.log"
    client = CuaClient(
        command=sys.executable,
        args=[str(SERVER), str(markers)],
        start_timeout=30,
        call_timeout=30,
    )
    try:
        assert client.call("ping", {"text": "one"})["text"] == "pong one"
        assert client.call("ping", {"text": "two"})["text"] == "pong two"
        assert client.running
        # start() is idempotent: the same process served both calls.
        starts = [line for line in _lines(markers) if line.startswith("start ")]
        assert len(starts) == 1, starts
    finally:
        client.stop()

    assert not client.running
    assert _wait_for(markers, "bye"), _lines(markers)


def test_a_failed_call_is_an_error_not_a_crash(tmp_path):
    markers = tmp_path / "server.log"
    client = CuaClient(
        command=sys.executable,
        args=[str(SERVER), str(markers)],
        start_timeout=30,
        call_timeout=30,
    )
    try:
        result = client.call("fail", {})
        assert result["is_error"]
        # The transport is still usable after a tool-level error.
        assert client.call("ping", {"text": "still"})["text"] == "pong still"
    finally:
        client.stop()


def test_tools_are_listed_from_the_running_driver(tmp_path):
    markers = tmp_path / "server.log"
    client = CuaClient(
        command=sys.executable,
        args=[str(SERVER), str(markers)],
        start_timeout=30,
        call_timeout=30,
    )
    try:
        names = [tool["name"] for tool in client.tools()]
        assert "ping" in names
        assert names == [tool["name"] for tool in client.tools()]
    finally:
        client.stop()


@pytest.mark.skipif(
    os.environ.get("CUA_DRIVER_SMOKE") != "1",
    reason="set CUA_DRIVER_SMOKE=1 to exercise the installed driver",
)
def test_the_installed_driver_lists_applications():
    with CuaClient() as client:
        result = client.call("list_apps", {})
    assert not result["is_error"], result
    assert "apps" in result["structured"]
