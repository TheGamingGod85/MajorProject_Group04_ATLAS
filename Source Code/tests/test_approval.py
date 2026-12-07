"""The approval lifecycle: policy, redaction, registry and every backend.

Mocks stand in for the browser, shell and desktop, so nothing here needs a
Linux box, a real desktop or an external service.
"""

from contextlib import contextmanager

from langchain_core.messages import AIMessage

from conftest import FakeComputer, ScriptedModel

from major_browser_agent import approval, events
from major_browser_agent.desktop.executor import DesktopExecutor
from major_browser_agent.desktop.profile import DesktopProfile
from major_browser_agent.executor import RISKY_TOOLS, Executor
from major_browser_agent.terminal import OsExecutor


@contextmanager
def _decisions(answer: str = "once"):
    """Install a decision approver and record every prompt it receives."""
    seen: list[dict] = []

    def decide(action, detail, **meta):
        seen.append({"action": action, "detail": detail, **meta})
        return answer

    previous = events.get_decision_approver()
    events.set_decision_approver(decide)
    try:
        yield seen
    finally:
        events.set_decision_approver(previous)


def _calls(*calls):
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"c{i}"}
            for i, (name, args) in enumerate(calls)
        ],
    )


def _browser(*responses):
    computer = FakeComputer()
    executor = Executor(computer, ScriptedModel(list(responses)))
    return executor, computer


# ---------------------------------------------------------------------------
# Policy: the tool AND its arguments decide
# ---------------------------------------------------------------------------


def test_read_only_browsing_is_silent():
    assert approval.classify("browser", "read_page", {}).required is False
    assert approval.classify("browser", "list_tabs", {}).required is False


def test_a_delete_click_is_destructive():
    gate = approval.classify("browser", "click_element", {"target": "Delete account"})
    assert gate.required
    assert gate.risk == approval.DESTRUCTIVE
    assert not gate.grantable


def test_a_payment_click_is_consequential():
    gate = approval.classify("browser", "click_element", {"target": "Pay now"})
    assert gate.risk == approval.CONSEQUENTIAL
    assert not gate.grantable


def test_typing_into_a_password_field_is_secret_and_redacted():
    gate = approval.classify(
        "browser", "type_into", {"target": "Password", "text": "hunter2"}
    )
    assert gate.risk == approval.SECRET
    assert "hunter2" not in gate.detail


def test_a_typed_credential_value_is_secret():
    gate = approval.classify(
        "browser", "type_into", {"target": "Search", "text": "token=abc123"}
    )
    assert gate.risk == approval.SECRET
    assert "abc123" not in gate.detail


def test_a_url_with_credentials_is_secret_and_redacted():
    gate = approval.classify(
        "browser", "navigate", {"url": "https://user:pw@example.com/private"}
    )
    assert gate.risk == approval.SECRET
    assert "pw" not in gate.detail
    assert "***" in gate.detail


def test_the_scope_of_a_navigation_is_the_host():
    gate = approval.classify("browser", "navigate", {"url": "https://Example.com/a"})
    assert gate.scope == "browser:navigate:example.com"


def test_redact_masks_common_credentials():
    assert "s3cret" not in approval.redact("password=s3cret")
    assert "abc" not in approval.redact("https://user:abc@example.com")
    assert "abcdefgh" not in approval.redact("Authorization: Bearer abcdefgh")


def test_every_built_browser_tool_is_classified():
    """A new browser tool must be added to the policy, not silently ungated."""
    executor, _ = _browser()
    built = {tool.name for tool in executor._tools}
    classified = set(approval.BROWSER_READ_ONLY) | set(RISKY_TOOLS)
    assert built == classified | {"open_new_window"}


# ---------------------------------------------------------------------------
# Registry: exactly one answer, only while the request is live
# ---------------------------------------------------------------------------


def test_the_first_answer_wins():
    registry = approval.ApprovalRegistry(timeout=1)
    request = registry.open("click_at", "click")
    assert registry.answer(request.id, "once") is request
    assert registry.answer(request.id, "chat") is None
    assert registry.wait(request) == "once"


def test_a_guessed_or_stale_id_matches_nothing():
    registry = approval.ApprovalRegistry(timeout=0.01)
    request = registry.open("click_at", "click")
    assert registry.answer("deadbeef-1", "once") is None
    assert registry.wait(request) == "block"
    assert request.expired


def test_a_restarted_process_cannot_replay_an_old_id():
    first = approval.ApprovalRegistry()
    second = approval.ApprovalRegistry()
    request = first.open("click_at", "click")
    assert second.answer(request.id, "once") is None


def test_cancelling_denies_every_request_still_waiting():
    registry = approval.ApprovalRegistry(timeout=5)
    request = registry.open("click_at", "click")
    assert registry.cancel_all() == [request]
    assert registry.wait(request) == "block"
    assert request.cancelled
    assert registry.answer(request.id, "once") is None


# ---------------------------------------------------------------------------
# Browser: pause, describe, resume only on approval
# ---------------------------------------------------------------------------


def test_a_denied_click_never_reaches_the_page():
    executor, computer = _browser(
        _calls(("click_at", {"x": 10, "y": 10})),
        _calls(("task_complete", {"summary": "stopped"})),
    )
    with _decisions("block"):
        executor.run_task("click the button")
    assert not any(name == "click_at" for name, _ in computer.actions)


def test_an_approved_click_runs():
    executor, computer = _browser(
        _calls(("click_at", {"x": 10, "y": 10})),
        _calls(("task_complete", {"summary": "clicked"})),
    )
    with _decisions("once") as seen:
        executor.run_task("click the button")
    assert any(name == "click_at" for name, _ in computer.actions)
    assert len(seen) == 1


def test_a_chat_grant_is_reused_for_the_same_action():
    executor, computer = _browser(
        _calls(
            ("click_at", {"x": 10, "y": 10}),
            ("click_at", {"x": 10, "y": 10}),
        ),
        _calls(("task_complete", {"summary": "clicked twice"})),
    )
    with _decisions("chat") as seen:
        executor.run_task("click it twice")
    assert len(seen) == 1
    assert len([name for name, _ in computer.actions if name == "click_at"]) == 2


def test_a_chat_grant_does_not_cover_a_destructive_action():
    executor, _ = _browser(
        _calls(
            ("click_element", {"target": "Next"}),
            ("click_element", {"target": "Delete account"}),
        ),
        _calls(("task_complete", {"summary": "done"})),
    )
    with _decisions("chat") as seen:
        executor.run_task("advance, then delete the account")
    assert len(seen) == 2
    assert seen[1]["risk"] == approval.DESTRUCTIVE


def test_a_chat_grant_does_not_cover_another_host():
    executor, _ = _browser(
        _calls(
            ("navigate", {"url": "https://a.example.com"}),
            ("navigate", {"url": "https://b.example.com"}),
        ),
        _calls(("task_complete", {"summary": "done"})),
    )
    with _decisions("chat") as seen:
        executor.run_task("visit both sites")
    assert len(seen) == 2


def test_a_chat_grant_does_not_cover_a_password():
    executor, _ = _browser(
        _calls(
            ("type_into", {"target": "Search", "text": "cats"}),
            ("type_into", {"target": "Password", "text": "hunter2"}),
        ),
        _calls(("task_complete", {"summary": "done"})),
    )
    with _decisions("chat") as seen:
        executor.run_task("search, then sign in")
    assert len(seen) == 2
    assert all("hunter2" not in item["detail"] for item in seen)


def test_a_failing_approver_blocks_instead_of_allowing():
    executor, computer = _browser(
        _calls(("click_at", {"x": 10, "y": 10})),
        _calls(("task_complete", {"summary": "stopped"})),
    )
    previous = events.get_decision_approver()

    def broken(*args, **kwargs):
        raise RuntimeError("the UI went away")

    events.set_decision_approver(broken)
    try:
        executor.run_task("click the button")
    finally:
        events.set_decision_approver(previous)
    assert not any(name == "click_at" for name, _ in computer.actions)


def test_read_only_tools_never_call_the_approver(monkeypatch):
    executor, _ = _browser(
        _calls(("list_tabs", {})),
        _calls(("task_complete", {"summary": "listed"})),
    )

    def refuse(*args, **kwargs):
        raise AssertionError("a read-only step asked for permission")

    monkeypatch.setattr(approval, "ask_console", refuse)
    previous = events.get_decision_approver()
    events.set_decision_approver(refuse)
    try:
        executor.run_task("list the tabs")
    finally:
        events.set_decision_approver(previous)


# ---------------------------------------------------------------------------
# Terminal and desktop: what a chat grant may and may not remember
# ---------------------------------------------------------------------------


def _terminal() -> OsExecutor:
    executor = OsExecutor.__new__(OsExecutor)
    executor._backend = None
    executor._grants = set()
    executor._approver = None
    return executor


def _desktop() -> DesktopExecutor:
    profile = DesktopProfile(
        platform="windows",
        session_type="native",
        available=True,
        semantic_background=True,
        raw_background=True,
        activation=True,
    )
    return DesktopExecutor(model=None, client=object(), profile=profile)


def test_a_terminal_write_grant_is_remembered():
    executor = _terminal()
    with _decisions("chat") as seen:
        assert executor._authorize("rm", "rm /tmp/x", risk="write", scope="rm:/tmp/x")[
            0
        ]
        assert executor._authorize("rm", "rm /tmp/x", risk="write", scope="rm:/tmp/x")[
            0
        ]
    assert len(seen) == 1


def test_terminal_destructive_and_secret_actions_are_never_remembered():
    executor = _terminal()
    with _decisions("chat") as seen:
        for risk in ("destructive", "secret"):
            assert executor._authorize("cmd", "cmd", risk=risk, scope="cmd:/tmp/x")[0]
            assert executor._authorize("cmd", "cmd", risk=risk, scope="cmd:/tmp/x")[0]
    assert len(seen) == 4


def test_a_terminal_prompt_redacts_the_command():
    executor = _terminal()
    with _decisions("once") as seen:
        executor._authorize(
            "curl",
            "curl -H 'Authorization: token=abc123'",
            risk="network",
            scope="curl:/tmp",
        )
    assert "abc123" not in seen[0]["detail"]


def test_a_desktop_input_grant_does_not_authorize_focus_or_kill():
    executor = _desktop()
    with _decisions("chat") as seen:
        assert executor._authorize(
            "click", "click", risk="input", scope="desktop:1:10"
        )[0]
        # A second window of the same app is covered by the app grant.
        assert executor._authorize(
            "click", "click", risk="input", scope="desktop:1:11"
        )[0]
        # Focus stealing and force-termination are always asked again.
        assert executor._authorize(
            "bring_to_front", "raise", risk="focus", scope="desktop:1:10"
        )[0]
        assert executor._authorize(
            "kill_app", "kill", risk="destructive", scope="desktop:1"
        )[0]
    assert [item["risk"] for item in seen] == ["input", "focus", "destructive"]


def test_desktop_launches_are_never_remembered():
    executor = _desktop()
    with _decisions("chat") as seen:
        executor._authorize(
            "launch_app", "launch", risk="launch", scope="desktop:launch"
        )
        executor._authorize(
            "launch_app", "launch", risk="launch", scope="desktop:launch"
        )
    assert len(seen) == 2


def test_typed_desktop_text_is_not_echoed_in_the_prompt():
    executor = _desktop()
    details: list[str] = []
    executor._execute = (
        lambda name, args, **kwargs: details.append(kwargs.get("detail")) or "ok"
    )
    tool = {tool.name: tool for tool in executor._tools}["type_text"]
    with _decisions("once"):
        tool.invoke({"pid": 1, "window_id": 10, "text": "hunter2"})
    assert details
    assert all("hunter2" not in detail for detail in details)
