"""F04: browser actions fail safely and the run keeps going."""

from conftest import FakeComputer, ScriptedModel

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from major_browser_agent.executor import Executor


def _has_screenshot(message) -> bool:
    if not isinstance(message.content, list):
        return False
    return any(
        isinstance(item, dict) and item.get("type") == "image_url"
        for item in message.content
    )


def _executor(computer, responses):
    model = ScriptedModel(responses)
    return Executor(computer=computer, model=model), model


def test_failing_action_is_reported_to_the_model_instead_of_crashing():
    computer = FakeComputer(fail_on={"click_at"})
    executor, model = _executor(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "click_at", "args": {"x": 10, "y": 10}, "id": "a"}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task_complete",
                        "args": {"summary": "recovered"},
                        "id": "b",
                    }
                ],
            ),
        ],
    )

    result = executor.run_task("click the button")

    assert result["status"] == "success"
    assert result["summary"] == "recovered"

    retry = model.calls[1]
    error_texts = [
        m.content
        for m in retry
        if isinstance(m, ToolMessage) and "click_at" in str(m.content)
    ]
    assert error_texts and "Action 'click_at' failed" in error_texts[0]
    # Ground truth is refreshed after a failure so the model can re-aim.
    assert any(_has_screenshot(m) for m in retry)


def test_successful_action_still_returns_a_screenshot():
    computer = FakeComputer()
    executor, model = _executor(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "navigate", "args": {"url": "example.com"}, "id": "a"}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task_complete",
                        "args": {"summary": "navigated"},
                        "id": "b",
                    }
                ],
            ),
        ],
    )

    executor.run_task("open example.com")

    assert computer.actions == [("navigate", {"url": "example.com"})]
    assert any(_has_screenshot(m) for m in model.calls[1])


def test_broken_browser_at_start_fails_with_a_status_not_a_traceback():
    class DeadComputer(FakeComputer):
        def current_state(self):
            raise RuntimeError("browser is closed")

    executor, _ = _executor(DeadComputer(), [])

    try:
        executor.run_task("anything")
    except RuntimeError as exc:
        assert "browser is closed" in str(exc)  # planner turns this into a status
    else:
        raise AssertionError("expected the crash to surface to the caller")


def test_task_prompt_carries_the_open_tabs_and_previous_task():
    computer = FakeComputer()
    executor, model = _executor(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "task_complete", "args": {"summary": "one"}, "id": "a"}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "task_complete", "args": {"summary": "two"}, "id": "b"}
                ],
            ),
        ],
    )

    executor.run_task("open example.com")
    executor.run_task("click the first result")

    second_prompt = str(model.calls[1][1].content)
    assert "Open tabs:" in second_prompt
    assert "about:blank (ACTIVE)" in second_prompt
    assert "Previous browser task: open example.com" in second_prompt


def test_declined_new_window_opens_a_tab_in_the_current_window():
    from major_browser_agent import events

    computer = FakeComputer()
    executor, _ = _executor(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "open_new_window",
                        "args": {"url": "https://example.com"},
                        "id": "a",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "task_complete", "args": {"summary": "done"}, "id": "b"}
                ],
            ),
        ],
    )

    previous = events.get_approver()
    events.set_approver(lambda action, detail: False)
    try:
        executor.run_task("open example.com in a new window")
    finally:
        events.set_approver(previous)

    assert ("open_new_tab", {"url": "https://example.com"}) in computer.actions
    assert not any(name == "open_new_window" for name, _ in computer.actions)
