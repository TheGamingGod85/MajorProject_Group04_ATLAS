"""F02: the Planner submits an ordered plan and delegates each step to the Browser-Executor."""

from conftest import ScriptedModel

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from major_browser_agent.planner import Planner


class StubExecutor:
    def __init__(self, explode=False):
        self.calls: list[str] = []
        self.explode = explode

    def run_task(self, task, max_iterations=10):
        self.calls.append(task)
        if self.explode:
            raise RuntimeError("browser died")
        return {
            "status": "success",
            "summary": f"did: {task}",
            "milestones": [],
            "final_url": "https://example.com",
            "tabs": [],
            "clarification_question": None,
        }


def _planner(tmp_path, responses, explode=False):
    model = ScriptedModel(responses)
    executor = StubExecutor(explode=explode)
    planner = Planner(
        executor=executor,
        model=model,
        memory_path=str(tmp_path / "remember.md"),
    )
    return planner, model, executor


def _tool_calls(*calls):
    return [
        AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}])
        for i, (name, args) in enumerate(calls)
    ]


def test_plans_then_delegates_every_step_in_order(tmp_path):
    plan = ["Open example.com", "Search for cats"]
    planner, model, executor = _planner(
        tmp_path,
        [
            *_tool_calls(("submit_plan", {"steps": plan})),
            *_tool_calls(("run_browser_task", {"task": "Open example.com"})),
            *_tool_calls(
                ("run_browser_task", {"task": "Search for cats on example.com"})
            ),
            AIMessage(content="Found it."),
        ],
    )

    assert planner.chat("go to example.com and search for cats") == "Found it."
    assert planner._plan == plan
    assert executor.calls == ["Open example.com", "Search for cats on example.com"]


def test_tool_results_report_plan_progress(tmp_path):
    planner, model, _ = _planner(
        tmp_path,
        [
            *_tool_calls(("submit_plan", {"steps": ["a", "b"]})),
            *_tool_calls(("run_browser_task", {"task": "a"})),
            *_tool_calls(("run_browser_task", {"task": "b"})),
            AIMessage(content="ok"),
        ],
    )
    planner.chat("do two things")

    def tool_contents(messages):
        return [m.content for m in messages if isinstance(m, ToolMessage)]

    seen = [c for call in model.calls for c in tool_contents(call)]
    assert any(c.startswith("Plan accepted (2 steps)") for c in seen)
    assert any(c.startswith("Plan step 1/2") for c in seen)
    assert any(c.startswith("Plan step 2/2") for c in seen)


def test_falls_back_to_single_delegation_without_a_plan(tmp_path):
    planner, model, executor = _planner(
        tmp_path,
        [
            *_tool_calls(("run_browser_task", {"task": "the whole task"})),
            AIMessage(content="done"),
        ],
    )

    assert planner.chat("do the thing") == "done"
    assert executor.calls == ["the whole task"]
    assert planner._plan == []


def test_browser_crash_is_reported_instead_of_raising(tmp_path):
    planner, _, executor = _planner(
        tmp_path,
        [
            *_tool_calls(("run_browser_task", {"task": "open gmail"})),
            AIMessage(content="The browser stopped responding."),
        ],
        explode=True,
    )

    assert planner.chat("open gmail") == "The browser stopped responding."
    assert executor.calls == ["open gmail"]


def test_understanding_block_is_attached_to_browser_instructions(tmp_path):
    planner, model, _ = _planner(tmp_path, [AIMessage(content="sure")])

    planner.chat("play lo-fi on YouTube Music")

    first_turn = "\n".join(str(m.content) for m in model.calls[0])
    assert "[Task understanding]" in first_turn
    assert "music.youtube.com" in first_turn


def test_conversation_messages_are_left_untouched(tmp_path):
    planner, model, _ = _planner(tmp_path, [AIMessage(content="hi!")])

    planner.chat("hello there")

    human = [m for m in model.calls[0] if isinstance(m, HumanMessage)][0]
    assert "[Task understanding]" not in str(human.content)
