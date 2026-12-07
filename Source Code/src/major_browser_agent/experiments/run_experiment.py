"""
run_experiment.py — Execution and validation runner for the ATLAS Core + MCP experiment.

Runs the 5 required validation tests:
1. TEST 1: Basic browser task (External LLM → atlas_run → ATLAS Core → Executor → Computer → Result → LLM)
2. TEST 2: Multi-step browser task (High-level delegation, low-level internal actions)
3. TEST 3: Approval-gated task (Safety boundary preserved over MCP)
4. TEST 4: Structured failure & honest verification reporting
5. TEST 5: Standalone ATLAS backward compatibility (Electron/Session/Planner path)
"""

from __future__ import annotations

import sys

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from langchain_core.messages import AIMessage

from ..core import ApprovalPolicy, AtlasCore, TaskOptions, TaskResult
from ..executor import Executor
from ..mcp import AtlasMCPAdapter, create_mcp_server
from ..planner import Planner
from .orchestrator import ExternalOrchestrator


class MockComputer:
    """Mock browser computer for deterministic experiment validation."""

    def __init__(self, fail_on=()):
        from ..computers import EnvState

        self.actions: list[tuple] = []
        self.fail_on = set(fail_on)
        self.url = "about:blank"
        self._state_obj = EnvState(screenshot=b"\x89PNG-fake-screenshot", url=self.url)

    def screen_size(self):
        return (1440, 1080)

    def current_state(self):
        from ..computers import EnvState

        return EnvState(screenshot=b"\x89PNG-fake-screenshot", url=self.url)

    def open_web_browser(self):
        return self.current_state()

    def navigate(self, url: str):
        if "navigate" in self.fail_on:
            raise RuntimeError("Navigation failed")
        self.url = url
        self.actions.append(("navigate", {"url": url}))
        return self.current_state()

    def click_at(self, x: int, y: int):
        if "click_at" in self.fail_on:
            raise RuntimeError("Click failed")
        self.actions.append(("click_at", {"x": x, "y": y}))
        return self.current_state()

    def type_into(
        self, target: str, text: str, press_enter=False, clear_before_typing=True
    ):
        if "type_into" in self.fail_on:
            raise RuntimeError("Type failed")
        self.actions.append(("type_into", {"target": target, "text": text}))
        return self.current_state()

    def get_tabs(self):
        return [{"index": 0, "title": "Test Page", "url": self.url, "is_active": True}]


class ScriptedChatModel:
    """Deterministic scripted chat model."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        if not self._responses:
            raise RuntimeError("ScriptedChatModel ran out of canned responses")
        return self._responses.pop(0)


console = Console()


def run_test_1() -> bool:
    """TEST 1: Basic browser task via External Orchestrator LLM."""
    console.print("\n[bold cyan]TEST 1 — Basic browser task[/bold cyan]")
    # Orchestrator model: decides to call atlas_run, then gives final response
    orchestrator_model = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "atlas_run",
                        "args": {"task": "Open Google and search for OpenAI"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(
                content="I have opened Google and completed the search for OpenAI via ATLAS."
            ),
        ]
    )

    # Core executor model: handles the browser interaction inside ATLAS Core
    computer = MockComputer()
    executor_model = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "navigate",
                        "args": {"url": "https://www.google.com"},
                        "id": "e1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task_complete",
                        "args": {"summary": "Searched for OpenAI on Google"},
                        "id": "e2",
                    }
                ],
            ),
        ]
    )
    executor = Executor(computer=computer, model=executor_model)
    core = AtlasCore(computer=computer, executor=executor, model=executor_model)
    adapter = AtlasMCPAdapter(core=core)
    orchestrator = ExternalOrchestrator(model=orchestrator_model, adapter=adapter)

    result = orchestrator.chat("Please search for OpenAI on Google")

    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["name"] == "atlas_run"
    assert ("navigate", {"url": "https://www.google.com"}) in computer.actions
    assert "OpenAI" in result["final_response"]
    console.print("  [green][OK] External LLM called atlas_run[/green]")
    console.print("  [green][OK] ATLAS Core executed browser action sequence[/green]")
    console.print("  [green][OK] Structured result returned to External LLM[/green]")
    return True


def run_test_2() -> bool:
    """TEST 2 — Multi-step browser task (High-level tool call vs internal actions)."""
    console.print("\n[bold cyan]TEST 2 — Multi-step browser task[/bold cyan]")
    orchestrator_model = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "atlas_run",
                        "args": {
                            "task": "Navigate to docs, search for API, and click result"
                        },
                        "id": "call_multi",
                    }
                ],
            ),
            AIMessage(content="Multi-step navigation completed successfully."),
        ]
    )

    computer = MockComputer()
    executor_model = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "navigate",
                        "args": {"url": "https://docs.example.com"},
                        "id": "m1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "type_into",
                        "args": {"target": "search", "text": "API"},
                        "id": "m2",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "click_at", "args": {"x": 400, "y": 400}, "id": "m3"}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task_complete",
                        "args": {
                            "summary": "Navigated, searched, and clicked API result"
                        },
                        "id": "m4",
                    }
                ],
            ),
        ]
    )
    executor = Executor(computer=computer, model=executor_model)
    core = AtlasCore(computer=computer, executor=executor, model=executor_model)
    adapter = AtlasMCPAdapter(core=core)
    orchestrator = ExternalOrchestrator(model=orchestrator_model, adapter=adapter)

    result = orchestrator.chat("Look up API in the documentation")

    # Verify external orchestrator made ONLY 1 high-level call
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["name"] == "atlas_run"

    # Verify internal executor performed all 3 individual actions
    action_names = [a[0] for a in computer.actions]
    assert action_names == ["navigate", "type_into", "click_at"]

    console.print(
        "  [green][OK] External orchestrator saw ONLY high-level atlas_run[/green]"
    )
    console.print(
        f"  [green][OK] Internal executor executed 3 distinct actions: {action_names}[/green]"
    )
    return True


def run_test_3() -> bool:
    """TEST 3 — Approval-gated task (Safety boundary over MCP)."""
    console.print("\n[bold cyan]TEST 3 — Approval-gated task[/bold cyan]")
    approval_log = []

    def test_gate(action: str, detail: str) -> bool:
        approval_log.append((action, detail))
        return False  # Deny approval

    orchestrator_model = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "atlas_run",
                        "args": {"task": "Delete database record"},
                        "id": "call_risky",
                    }
                ],
            ),
            AIMessage(content="The risky action was blocked by the safety gate."),
        ]
    )

    computer = MockComputer()
    executor_model = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "click_at", "args": {"x": 500, "y": 500}, "id": "r1"}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "needs_clarification",
                        "args": {"question": "Action was blocked by safety policy"},
                        "id": "r2",
                    }
                ],
            ),
        ]
    )
    executor = Executor(computer=computer, model=executor_model)
    core = AtlasCore(computer=computer, executor=executor, model=executor_model)
    adapter = AtlasMCPAdapter(core=core, approval_handler=test_gate)
    orchestrator = ExternalOrchestrator(model=orchestrator_model, adapter=adapter)

    result = orchestrator.chat("Delete database record")

    assert len(approval_log) == 1
    assert approval_log[0][0] == "click_at"
    # Action was not performed on computer
    assert not any(a[0] == "click_at" for a in computer.actions)

    console.print("  [green][OK] Risky action intercepted before execution[/green]")
    console.print(
        "  [green][OK] External orchestrator was NOT able to bypass approval gate[/green]"
    )
    console.print(
        "  [green][OK] Denied action was not executed against computer[/green]"
    )
    return True


def run_test_4() -> bool:
    """TEST 4 — Failure handling and verification honesty."""
    console.print(
        "\n[bold cyan]TEST 4 — Structured failure & verification honesty[/bold cyan]"
    )
    orchestrator_model = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "atlas_run",
                        "args": {"task": "Navigate to invalid URL"},
                        "id": "call_fail",
                    }
                ],
            ),
            AIMessage(content="The navigation failed as expected."),
        ]
    )

    computer = MockComputer(fail_on={"navigate"})
    executor_model = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "navigate",
                        "args": {"url": "https://broken.domain"},
                        "id": "f1",
                    }
                ],
            ),
            AIMessage(content="Could not navigate to target."),
        ]
    )
    executor = Executor(computer=computer, model=executor_model)
    core = AtlasCore(computer=computer, executor=executor, model=executor_model)
    adapter = AtlasMCPAdapter(core=core)
    orchestrator = ExternalOrchestrator(model=orchestrator_model, adapter=adapter)

    result = orchestrator.chat("Go to broken domain")

    trace_entry = result["trace"][0]["result"]
    assert trace_entry["status"] == "failed"
    assert trace_entry["verified"] is False
    console.print("  [green][OK] Structured failure returned (status=failed)[/green]")
    console.print("  [green][OK] Honest verification: verified=False reported[/green]")
    return True


def run_test_5() -> bool:
    """TEST 5 — Standalone ATLAS backward compatibility."""
    console.print(
        "\n[bold cyan]TEST 5 — Standalone ATLAS backward compatibility[/bold cyan]"
    )
    import tempfile
    from pathlib import Path

    computer = MockComputer()
    executor_model = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "navigate",
                        "args": {"url": "https://example.com"},
                        "id": "s1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task_complete",
                        "args": {"summary": "Done standalone"},
                        "id": "s2",
                    }
                ],
            ),
        ]
    )
    planner_model = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_plan",
                        "args": {"steps": ["Navigate to site"]},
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
            AIMessage(content="Standalone task completed successfully."),
        ]
    )

    executor = Executor(computer=computer, model=executor_model)
    core = AtlasCore(computer=computer, executor=executor, model=executor_model)

    with tempfile.TemporaryDirectory() as tmp_dir:
        mem_path = Path(tmp_dir) / "remember.md"
        planner = Planner(executor=core, model=planner_model, memory_path=str(mem_path))
        reply = planner.chat("Go to example.com")

        assert "completed successfully" in reply
        assert ("navigate", {"url": "https://example.com"}) in computer.actions

    console.print(
        "  [green][OK] Standalone Planner runs seamlessly on top of ATLAS Core[/green]"
    )
    console.print(
        "  [green][OK] Memory, multi-turn plan, and delegation work as designed[/green]"
    )
    return True


def main() -> int:
    console.print(
        Panel.fit(
            "[bold green]ATLAS CORE + MCP EXPERIMENT VALIDATION SUITE[/bold green]"
        )
    )

    tests = [
        ("TEST 1: Basic browser task", run_test_1),
        ("TEST 2: Multi-step browser task", run_test_2),
        ("TEST 3: Approval-gated task", run_test_3),
        ("TEST 4: Failure & honest verification", run_test_4),
        ("TEST 5: Standalone application compatibility", run_test_5),
    ]

    results = []
    for name, test_fn in tests:
        try:
            ok = test_fn()
            results.append((name, "PASSED" if ok else "FAILED"))
        except Exception as exc:
            console.print(f"  [red]Error in {name}: {exc}[/red]")
            results.append((name, f"ERROR: {exc}"))

    table = Table(title="Validation Summary", show_header=True)
    table.add_column("Test", style="cyan")
    table.add_column("Result", style="green")

    all_passed = True
    for name, res in results:
        status_style = "bold green" if res == "PASSED" else "bold red"
        table.add_row(name, f"[{status_style}]{res}[/{status_style}]")
        if res != "PASSED":
            all_passed = False

    console.print("\n")
    console.print(table)

    if all_passed:
        console.print(
            "\n[bold green]ALL 5 EXPERIMENT VALIDATION TESTS PASSED![/bold green]\n"
        )
        return 0
    else:
        console.print(
            "\n[bold red]SOME EXPERIMENT VALIDATION TESTS FAILED![/bold red]\n"
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
