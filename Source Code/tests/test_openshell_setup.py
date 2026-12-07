"""`atlas-setup` is a thin, honest wrapper — these pin its three answers."""

from __future__ import annotations

import subprocess

import major_browser_agent.openshell_setup as setup


def test_non_linux_says_there_is_nothing_to_do(monkeypatch, capsys):
    monkeypatch.setattr(setup, "is_linux", lambda: False)
    assert setup.main([]) == 0
    out = capsys.readouterr().out
    assert "Linux only" in out
    assert "browser agent works" in out


def test_missing_bootstrap_script_points_at_the_manual_command(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.setattr(setup, "is_linux", lambda: True)
    monkeypatch.setattr(setup, "SCRIPT", tmp_path / "missing.sh")
    assert setup.main([]) == 2
    out = capsys.readouterr().out
    assert "not found" in out
    assert "install.sh" in out


def test_flags_are_forwarded_to_the_bootstrap_script(monkeypatch, tmp_path):
    script = tmp_path / "install-openshell.sh"
    script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    seen: dict = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(setup, "is_linux", lambda: True)
    monkeypatch.setattr(setup, "SCRIPT", script)
    monkeypatch.setattr(setup.subprocess, "run", fake_run)
    assert setup.main(["--install", "--yes"]) == 0
    assert seen["argv"] == ["/bin/sh", str(script), "--install", "--yes"]
