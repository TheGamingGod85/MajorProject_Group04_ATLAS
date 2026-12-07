"""Independent task verification: evidence, verdicts, and graph integration.

Every test uses fake tools/models — no browser, sandbox or database server.
"""

from __future__ import annotations

from conftest import FakeComputer, ScriptedModel
from langchain_core.messages import AIMessage

from major_browser_agent.core import (
    AtlasCore,
    BrowserVerifier,
    CallbackVerifier,
    DefaultVerifier,
    DesktopVerifier,
    TaskResult,
    TerminalVerifier,
    normalize_verification,
    register_verifier,
    verifier_for,
)
from major_browser_agent.executor import Executor
from major_browser_agent.planner import Planner


def _result(status="success", checks=None, kind="browser", url=""):
    return TaskResult(
        status=status,
        summary="done",
        final_url=url,
        metadata={"verification": {"kind": kind, "checks": checks or []}},
    )


# ---------------------------------------------------------------------------
# Verdict model
# ---------------------------------------------------------------------------


def test_legacy_verifier_returns_are_normalized():
    assert normalize_verification((True, "ok")).status == "verified"
    # A legacy False was "not verified", not "contradicted" — keep it honest.
    assert normalize_verification((False, "nope")).status == "inconclusive"
    assert normalize_verification(True).status == "verified"
    assert normalize_verification("weird").status == "inconclusive"


def test_default_verifier_does_not_fake_verification():
    verdict = DefaultVerifier().verify("x", _result())
    assert verdict.status == "inconclusive"
    assert "not configured" in verdict.details


# ---------------------------------------------------------------------------
# Backend verifiers
# ---------------------------------------------------------------------------


def test_browser_verifier_confirms_an_observed_change():
    verdict = BrowserVerifier().verify(
        "open", _result(checks=[{"action": "navigate", "status": "verified"}])
    )
    assert verdict.status == "verified"


def test_browser_verifier_fails_when_an_action_errored():
    verdict = BrowserVerifier().verify(
        "open",
        _result(checks=[{"action": "click", "status": "failed", "detail": "boom"}]),
    )
    assert verdict.status == "failed"


def test_browser_verifier_is_inconclusive_without_evidence():
    assert BrowserVerifier().verify("open", _result()).status == "inconclusive"


def test_terminal_verifier_checks_post_write_state():
    ok = TerminalVerifier().verify(
        "write",
        _result(
            kind="terminal",
            checks=[{"action": "write_file", "kind": "write", "status": "verified"}],
        ),
    )
    assert ok.status == "verified"

    bad = TerminalVerifier().verify(
        "write",
        _result(
            kind="terminal",
            checks=[
                {
                    "action": "write_file",
                    "kind": "write",
                    "status": "failed",
                    "detail": "size=0",
                }
            ],
        ),
    )
    assert bad.status == "failed"


def test_terminal_verifier_fails_on_the_last_command_exit_code():
    verdict = TerminalVerifier().verify(
        "install",
        _result(
            kind="terminal",
            checks=[
                {"action": "echo", "kind": "command", "status": "verified"},
                {"action": "false", "kind": "command", "status": "failed"},
            ],
        ),
    )
    assert verdict.status == "failed"


def test_terminal_read_only_task_is_not_over_verified():
    assert TerminalVerifier().verify("list", _result(kind="terminal")).status == (
        "inconclusive"
    )


def test_desktop_verifier_uses_the_driver_effect():
    confirmed = DesktopVerifier().verify(
        "click", _result(kind="desktop", checks=[{"status": "verified"}])
    )
    assert confirmed.status == "verified"
    noop = DesktopVerifier().verify(
        "click", _result(kind="desktop", checks=[{"status": "failed"}])
    )
    assert noop.status == "failed"


def test_callback_and_registry_let_a_new_backend_verify_itself():
    registry = CallbackVerifier(lambda task, result, computer: (True, "custom ok"))
    register_verifier("custom", registry)
    assert verifier_for("custom") is registry
    assert registry.verify("x", _result()).status == "verified"


# ---------------------------------------------------------------------------
# ATLAS Core: execution success is not verification success
# ---------------------------------------------------------------------------


def _core(computer, responses):
    model = ScriptedModel(responses)
    executor = Executor(computer=computer, model=model)
    return AtlasCore(computer=computer, executor=executor, model=model)


def _navigate_then_complete():
    return [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "navigate", "args": {"url": "https://example.com"}, "id": "1"}
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[{"name": "task_complete", "args": {"summary": "opened"}, "id": "2"}],
        ),
    ]


def test_core_verifies_a_browser_task_from_page_state():
    computer = FakeComputer(
        fingerprints=[{"url": "about:blank", "text": ""}, {"url": "x", "text": "hello"}]
    )
    result = _core(computer, _navigate_then_complete()).execute_task("open example.com")

    assert result.status == "success"
    assert result.verification_status == "verified"
    assert result.verified is True


def test_core_downgrades_success_when_verification_fails():
    computer = FakeComputer(
        fail_on={"click_at"},
        fingerprints=[{"url": "about:blank"}, {"url": "about:blank"}],
    )
    result = _core(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "click_at", "args": {"x": 1, "y": 1}, "id": "1"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "task_complete", "args": {"summary": "done"}, "id": "2"}],
            ),
        ],
    ).execute_task("click it", options=None)

    assert result.verification_status == "failed"
    assert result.status == "failed"


# ---------------------------------------------------------------------------
# Planner / task graph
# ---------------------------------------------------------------------------


class StubBackend:
    def __init__(self, checks, kind="browser"):
        self.calls: list[str] = []
        self.checks = checks
        self.kind = kind
        self._approver = None

    def run_task(self, task, max_iterations=10):
        self.calls.append(task)
        return {
            "status": "success",
            "summary": f"did: {task}",
            "milestones": [],
            "clarification_question": None,
            "verification": {"kind": self.kind, "checks": self.checks},
        }

    def close(self):
        pass


def test_graph_aggregates_verification_and_passes_verified_nodes():
    browser = StubBackend([{"action": "navigate", "status": "verified"}])
    terminal = StubBackend(
        [{"action": "write_file", "kind": "write", "status": "verified"}],
        kind="terminal",
    )
    planner = Planner(executor=browser, model=None, os_executor=terminal)

    result = planner.run(
        "hybrid",
        plan=[
            {"task": "write the file", "agent": "terminal"},
            {"task": "open the site", "agent": "browser", "depends_on": [1]},
        ],
    )

    assert result["status"] == "success"
    assert result["verification_status"] == "verified"
    assert [n["verification_status"] for n in result["nodes"]] == [
        "verified",
        "verified",
    ]


def test_failed_verification_fails_the_node_and_blocks_dependents():
    browser = StubBackend(
        [{"action": "click", "status": "failed", "detail": "no change"}]
    )
    terminal = StubBackend([], kind="terminal")
    planner = Planner(executor=browser, model=None, os_executor=terminal)

    result = planner.run(
        "hybrid",
        plan=[
            {"task": "click the button", "agent": "browser"},
            {"task": "write a log", "agent": "terminal", "depends_on": [1]},
        ],
    )

    assert result["status"] == "failed"
    assert result["verification_status"] == "failed"
    assert result["nodes"][0]["status"] == "failed"
    assert result["nodes"][1]["status"] == "blocked"
    assert terminal.calls == []
