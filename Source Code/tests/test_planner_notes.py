"""Mid-task notes: text typed while a task runs must reach the planner.

Covers the two halves of the queue:
- inject() during a model call is absorbed before the next step
- take_pending() sweeps notes that arrive after the final step (leftovers)
"""

from langchain_core.messages import AIMessage

from major_browser_agent.planner import Planner


class StubModel:
    def __init__(self):
        self.planner = None
        self.seen = []
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append([m.content for m in messages])
        self.calls += 1
        if self.calls == 1:
            # user types while the model is thinking
            self.planner.inject("also pick the cheapest option")
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "update_memory", "args": {"content": "stub"}, "id": "c1"},
                ],
            )
        return AIMessage(content="done")


def _planner(tmp_path):
    model = StubModel()
    planner = Planner(
        executor=None,
        model=model,
        memory_path=str(tmp_path / "remember.md"),
    )
    model.planner = planner
    return planner, model


def test_note_typed_mid_task_is_absorbed_before_next_step(tmp_path):
    planner, model = _planner(tmp_path)

    assert planner.chat("do a task") == "done"
    assert any("cheapest option" in c for c in model.seen[1])
    assert planner.take_pending() == []


def test_take_pending_sweeps_leftovers(tmp_path):
    planner, _ = _planner(tmp_path)

    planner.inject("one")
    planner.inject("two")
    assert planner.take_pending() == ["one", "two"]
    assert planner.take_pending() == []
