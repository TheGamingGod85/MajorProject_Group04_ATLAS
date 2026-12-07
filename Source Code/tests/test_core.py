"""
test_core.py — Tests for ATLAS Core runtime, policy, approval, and verification.
"""

import pytest
from conftest import FakeComputer, ScriptedModel
from langchain_core.messages import AIMessage, ToolMessage

from major_browser_agent.core import (
    ApprovalPolicy,
    AtlasCore,
    DefaultVerifier,
    TaskOptions,
    TaskResult,
    UrlMatchVerifier,
)
from major_browser_agent.executor import Executor


def _make_core(computer, responses, policy=None, verifier=None, telemetry_sink=None):
    model = ScriptedModel(responses)
    executor = Executor(computer=computer, model=model)
    return AtlasCore(
        computer=computer,
        executor=executor,
        model=model,
        policy=policy,
        verifier=verifier,
        telemetry_sink=telemetry_sink,
    )


def test_core_lifecycle():
    computer = FakeComputer()
    core = _make_core(computer, [])
    assert not core.is_active
    core.start()
    assert core.is_active
    core.close()
    assert not core.is_active


def test_core_execute_basic_task_success():
    computer = FakeComputer()
    core = _make_core(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "navigate",
                        "args": {"url": "https://google.com"},
                        "id": "1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task_complete",
                        "args": {"summary": "Opened Google"},
                        "id": "2",
                    }
                ],
            ),
        ],
    )

    result = core.execute_task("Open Google")
    assert isinstance(result, TaskResult)
    assert result.status == "success"
    assert result.summary == "Opened Google"
    assert result.final_url == "https://google.com"
    assert "task_complete" in result.milestones
    # Crucial rule: an action that cannot be observed is not claimed verified
    assert result.verified is False
    assert result.verification_status == "inconclusive"
    assert "not available to confirm" in (result.verification_details or "")


def test_core_verification_with_verifier():
    computer = FakeComputer()
    verifier = UrlMatchVerifier("google.com")
    core = _make_core(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "navigate",
                        "args": {"url": "https://google.com"},
                        "id": "1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task_complete",
                        "args": {"summary": "Navigated to Google"},
                        "id": "2",
                    }
                ],
            ),
        ],
        verifier=verifier,
    )

    result = core.execute_task("Navigate to Google")
    assert result.status == "success"
    assert result.verified is True
    assert "matched pattern" in (result.verification_details or "")


def test_core_approval_gate_invoked_for_risky_action():
    computer = FakeComputer()
    approval_checks = []

    def test_approver(action: str, detail: str) -> bool:
        approval_checks.append((action, detail))
        return True

    core = _make_core(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "click_at", "args": {"x": 500, "y": 300}, "id": "c1"}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task_complete",
                        "args": {"summary": "Clicked button"},
                        "id": "c2",
                    }
                ],
            ),
        ],
    )

    result = core.execute_task("Click the button", approval_handler=test_approver)
    assert result.status == "success"
    assert len(approval_checks) == 1
    assert approval_checks[0][0] == "click_at"


def test_core_approval_denial_blocks_action():
    computer = FakeComputer()
    approval_checks = []

    def denying_approver(action: str, detail: str) -> bool:
        approval_checks.append((action, detail))
        return False  # Deny the risky tool

    core = _make_core(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "click_at", "args": {"x": 500, "y": 300}, "id": "c1"}
                ],
            ),
            # After user denies, model receives denial message and explains to user
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "needs_clarification",
                        "args": {"question": "Click was denied by policy"},
                        "id": "c2",
                    }
                ],
            ),
        ],
    )

    result = core.execute_task(
        "Click the dangerous button", approval_handler=denying_approver
    )
    assert len(approval_checks) == 1
    assert result.status == "needs_clarification"
    # Action was not performed against computer
    assert not any(act[0] == "click_at" for act in computer.actions)


def test_core_handles_failure_without_crashing():
    computer = FakeComputer(fail_on={"click_at"})
    core = _make_core(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "click_at", "args": {"x": 100, "y": 100}, "id": "f1"}
                ],
            ),
            # Model stops without completing
            AIMessage(content="Could not click button and cannot proceed."),
        ],
    )

    result = core.execute_task(
        "Click broken element", options=TaskOptions(max_iterations=2)
    )
    assert result.status == "failed"
    assert result.verified is False
    assert (
        "stopped without completing" in result.summary.lower()
        or "could not click" in result.summary.lower()
    )


def test_core_empty_task_returns_structured_failure():
    computer = FakeComputer()
    core = _make_core(computer, [])
    result = core.execute_task("   ")
    assert result.status == "failed"
    assert result.error == "Empty task description"


def test_core_telemetry_sink():
    computer = FakeComputer()
    telemetry_records = []

    core = _make_core(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "task_complete", "args": {"summary": "Done"}, "id": "1"}
                ],
            ),
        ],
        telemetry_sink=lambda entry: telemetry_records.append(entry),
    )

    result = core.execute_task("Quick check")
    assert result.status == "success"
    assert len(telemetry_records) == 1
    assert telemetry_records[0]["task"] == "Quick check"
    assert telemetry_records[0]["result"]["status"] == "success"


def test_core_start_calls_exit_on_enter_failure():
    """Failed Playwright/__enter__ startup must run __exit__ so asyncio loops don't leak."""

    class FailingEnterComputer(FakeComputer):
        def __init__(self):
            super().__init__()
            self.exit_calls = 0

        def __enter__(self):
            raise RuntimeError("browser launch failed")

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.exit_calls += 1

    computer = FailingEnterComputer()
    core = AtlasCore(computer=computer, model=ScriptedModel([]))

    with pytest.raises(RuntimeError, match="browser launch failed"):
        core.start()

    assert computer.exit_calls == 1
    assert core._computer is None


def test_playwright_computer_stops_playwright_on_startup_failure(monkeypatch):
    """PlaywrightComputer.__enter__ cleans up sync_playwright() if browser launch raises."""
    from types import SimpleNamespace
    from major_browser_agent.computers.playwright import playwright as pw_mod

    stopped = []

    class FakeChromium:
        def launch(self, **kwargs):
            raise RuntimeError("launch exploded")

    fake_pw = SimpleNamespace(
        chromium=FakeChromium(),
        stop=lambda: stopped.append(True),
    )
    monkeypatch.setattr(
        pw_mod, "sync_playwright", lambda: SimpleNamespace(start=lambda: fake_pw)
    )

    comp = pw_mod.PlaywrightComputer(screen_size=(1280, 720), initial_url="about:blank")
    with pytest.raises(RuntimeError, match="launch exploded"):
        comp.__enter__()

    assert stopped == [True]
    assert comp._playwright is None
