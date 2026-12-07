"""End-to-end: user instruction → understanding → plan → browser execution."""

from conftest import FakeComputer, ScriptedModel

from langchain_core.messages import AIMessage

from major_browser_agent.executor import Executor
from major_browser_agent.planner import Planner
from major_browser_agent.understanding import understand


def test_instruction_flows_through_the_whole_pipeline(tmp_path):
    instruction = "go to example.com and search for cats"

    # 1) Understanding
    parsed = understand(instruction)
    assert parsed.kind == "browser"
    assert parsed.site == "example.com"

    # 2) Planner: ordered plan, then one delegation per step
    planner_model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_plan",
                        "args": {
                            "steps": [
                                "Open example.com",
                                "Type 'cats' in the search box",
                            ]
                        },
                        "id": "p1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "run_browser_task",
                        "args": {"task": "Navigate to https://example.com"},
                        "id": "p2",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "run_browser_task",
                        "args": {
                            "task": "On https://example.com, type 'cats' into the search box and press enter"
                        },
                        "id": "p3",
                    }
                ],
            ),
            AIMessage(content="Searched for cats on example.com."),
        ]
    )

    # 3) Browser-Executor: acts on each step against the browser backend
    executor_model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "navigate",
                        "args": {"url": "https://example.com"},
                        "id": "e1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task_complete",
                        "args": {"summary": "opened example.com"},
                        "id": "e2",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "type_text_at",
                        "args": {
                            "x": 500,
                            "y": 200,
                            "text": "cats",
                            "press_enter": True,
                        },
                        "id": "e3",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task_complete",
                        "args": {"summary": "typed cats"},
                        "id": "e4",
                    }
                ],
            ),
        ]
    )

    computer = FakeComputer()
    executor = Executor(computer=computer, model=executor_model)
    planner = Planner(
        executor=executor,
        model=planner_model,
        memory_path=str(tmp_path / "remember.md"),
    )

    reply = planner.chat(instruction)

    # Planner kept its plan and delegated each step separately
    assert planner._plan == ["Open example.com", "Type 'cats' in the search box"]
    # Browser actually executed both steps, in order
    assert [name for name, _ in computer.actions] == ["navigate", "type_text_at"]
    assert computer.actions[1][1]["text"] == "cats"
    assert computer.url == "https://example.com"
    # Each Browser-Executor run was a fresh, self-contained step
    step_tasks = []
    for call in executor_model.calls:
        for m in call:
            chunks = m.content if isinstance(m.content, list) else [{"text": m.content}]
            step_tasks += [
                c["text"]
                for c in chunks
                if isinstance(c, dict) and str(c.get("text", "")).startswith("Task: ")
            ]
    tasks = list(
        dict.fromkeys(step_tasks)
    )  # one distinct task per Browser-Executor run
    assert len(tasks) == 2
    assert "cats" in tasks[1]
    # Planner summarised back to the user
    assert reply == "Searched for cats on example.com."
