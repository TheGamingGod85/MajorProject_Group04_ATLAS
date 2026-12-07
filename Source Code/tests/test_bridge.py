"""Smoke test for the Electron bridge protocol (spawned as a real subprocess)."""

import json
import os
import subprocess
import sys
from pathlib import Path

from major_browser_agent import events

ROOT = Path(__file__).resolve().parents[1]


def test_activity_sink():
    seen = []
    events.set_sink(seen.append)
    try:
        events.activity("Browser-Executor → click_at(x=1, y=2)")
        assert seen == [
            {"type": "activity", "text": "Browser-Executor → click_at(x=1, y=2)"}
        ]
    finally:
        events.set_sink(None)


def test_bridge_ready_bad_json_then_exit():
    proc = subprocess.Popen(
        [sys.executable, "-m", "major_browser_agent.bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
    )
    proc.stdin.write('this is not json\n{"type": "\u2554bad"}\n{"type": "exit"}\n')
    proc.stdin.flush()
    out, _ = proc.communicate(timeout=60)

    events = [json.loads(line) for line in out.splitlines()]
    assert events[0] == {"type": "ready"}
    # two rejected lines — including non-ASCII, which used to kill the worker
    # on Windows' cp1252 pipes (UnicodeEncodeError in emit())
    assert len([e for e in events if e["type"] == "error"]) == 2
    assert proc.returncode == 0


def test_voice_status_get_answers_over_the_wire(tmp_path):
    """The Settings page asks for the local model state on open."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "major_browser_agent.bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
        env={**os.environ, "ATLAS_CONFIG_DIR": str(tmp_path)},
    )
    proc.stdin.write(
        json.dumps({"type": "voice_status_get"})
        + "\n"
        + json.dumps({"type": "exit"})
        + "\n"
    )
    proc.stdin.flush()
    out, _ = proc.communicate(timeout=60)

    events = [json.loads(line) for line in out.splitlines()]
    statuses = [e for e in events if e["type"] == "voice_status"]
    assert len(statuses) == 1
    assert statuses[0]["model"] == "nemo-parakeet-tdt-0.6b-v3"
    assert statuses[0]["downloaded"] is False
    assert statuses[0]["state"] == "absent"
    assert proc.returncode == 0


def test_schedules_get_answers_over_the_wire():
    """The Schedules dialog's round trip. Empty rows, not a crash, with no DB."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "major_browser_agent.bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
    )
    proc.stdin.write(
        json.dumps({"type": "schedules_get"})
        + "\n"
        + json.dumps({"type": "exit"})
        + "\n"
    )
    proc.stdin.flush()
    out, _ = proc.communicate(timeout=60)

    events = [json.loads(line) for line in out.splitlines()]
    schedules = [e for e in events if e["type"] == "schedules"]
    assert len(schedules) == 1
    # No database configured is a normal state, not an error worth surfacing.
    assert schedules[0]["rows"] == []
    assert proc.returncode == 0


def test_schedules_get_includes_retired_rows():
    """The dialog's "show finished" toggle needs disabled rows in the payload."""
    import inspect

    from major_browser_agent import bridge

    assert "include_disabled=True" in inspect.getsource(bridge.main)


def test_schedule_cancel_without_an_id_is_rejected_not_crashed():
    proc = subprocess.Popen(
        [sys.executable, "-m", "major_browser_agent.bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
    )
    proc.stdin.write(
        json.dumps({"type": "schedule_cancel"})
        + "\n"
        + json.dumps({"type": "exit"})
        + "\n"
    )
    proc.stdin.flush()
    out, _ = proc.communicate(timeout=60)

    events = [json.loads(line) for line in out.splitlines()]
    errors = [e for e in events if e["type"] == "error"]
    assert errors and "schedule_id" in errors[0]["text"]
    assert proc.returncode == 0
