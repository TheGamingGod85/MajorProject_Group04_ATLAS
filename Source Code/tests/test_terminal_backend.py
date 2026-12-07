"""Tests for the terminal backend layer.

Two kinds here:

  * Deterministic units (path translation, fallback, local execution) that run
    anywhere.
  * A real OpenShell integration test that drives an actual sandbox. It is
    skipped when no gateway is reachable, but on a machine with the gateway up
    (the Fedora dev box) it exercises the real runtime — commands, the
    bind-mounted workspace, and persistent sandbox state.
"""

from __future__ import annotations

import pathlib
import shutil
import uuid

import pytest

from major_browser_agent.terminal import (
    SANDBOX_WORKSPACE,
    LocalBackend,
    OpenShellBackend,
    TerminalExecutor,
    build_default_backend,
)


def _gateway_up() -> bool:
    try:
        backend = OpenShellBackend()
        up = backend.available()
        backend.close()
        return up
    except Exception:
        return False


GATEWAY_UP = _gateway_up()
requires_gateway = pytest.mark.skipif(not GATEWAY_UP, reason="no OpenShell gateway")


# ---------------------------------------------------------------------------
# Deterministic units
# ---------------------------------------------------------------------------


def test_sandbox_path_maps_the_workspace_and_passes_through_the_rest():
    # Resolve the host root the same way the backend does: on Windows a
    # leading-slash path is drive-relative, so "/work" alone would not match.
    host = str(pathlib.Path("/work").resolve())
    backend = OpenShellBackend(workspace_host=host)
    assert backend._sandbox_path(host) == SANDBOX_WORKSPACE
    assert backend._sandbox_path(host + "/a/b.txt") == f"{SANDBOX_WORKSPACE}/a/b.txt"
    # Anything outside the mount is a sandbox path already.
    assert backend._sandbox_path("/etc/hosts") == "/etc/hosts"


def test_build_default_backend_refuses_the_local_fallback_by_default(monkeypatch):
    monkeypatch.setattr(OpenShellBackend, "available", lambda self: False)
    with pytest.raises(RuntimeError):
        build_default_backend()


def test_build_default_backend_falls_back_to_local_only_when_allowed(monkeypatch):
    monkeypatch.setattr(OpenShellBackend, "available", lambda self: False)
    assert isinstance(build_default_backend(allow_local=True), LocalBackend)


def test_local_backend_runs_a_command_and_captures_output():
    result = LocalBackend().run("echo terminal-ok")
    assert result.exit_code == 0
    assert result.stdout.strip() == "terminal-ok"
    assert result.error == ""


def test_default_executor_backend_keeps_refusals_unrunnable(monkeypatch):
    import subprocess

    from major_browser_agent import events

    executor = TerminalExecutor.__new__(TerminalExecutor)  # class default backend

    def boom(*a, **k):  # pragma: no cover - must never fire
        raise AssertionError("refused command reached the backend")

    monkeypatch.setattr(subprocess, "run", boom)
    assert "REFUSED" in executor._execute("rm -rf /", 5)


# ---------------------------------------------------------------------------
# Real OpenShell sandbox (skipped without a gateway)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sandbox():
    if not GATEWAY_UP:
        pytest.skip("no OpenShell gateway")
    backend = OpenShellBackend()
    backend.ensure()
    try:
        yield backend
    finally:
        backend.close()


@requires_gateway
def test_real_sandbox_runs_in_the_mounted_workspace(sandbox):
    result = sandbox.run("pwd && uname -s")
    assert result.exit_code == 0, result.error
    assert SANDBOX_WORKSPACE in result.stdout
    assert "Linux" in result.stdout


@requires_gateway
def test_real_sandbox_state_persists_across_commands(sandbox):
    # A mark in the sandbox's own /tmp (not the mount) proves the container
    # persists between exec calls, which is what "persistent terminal" means.
    sandbox.run("rm -f /tmp/atlas_persist_probe")
    sandbox.run("echo persisted > /tmp/atlas_persist_probe")
    assert sandbox.run("cat /tmp/atlas_persist_probe").stdout.strip() == "persisted"


@requires_gateway
def test_real_sandbox_write_reaches_the_host_workspace(sandbox):
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    scratch = repo_root / f".atlas_terminal_test_{uuid.uuid4().hex[:8]}"
    try:
        out = sandbox.write_file(str(scratch / "note.txt"), "round trip\nline two")
        assert "Wrote 2 lines" in out, out
        # The file must exist on the real host filesystem, via the bind mount.
        assert (scratch / "note.txt").read_text(encoding="utf-8") == (
            "round trip\nline two"
        )
        # And reading it back through the sandbox agrees.
        assert "round trip" in sandbox.read_file(str(scratch / "note.txt"))
        listing = sandbox.list_dir(str(scratch), show_hidden=False)
        assert "note.txt" in listing
    finally:
        shutil.rmtree(scratch, ignore_errors=True)