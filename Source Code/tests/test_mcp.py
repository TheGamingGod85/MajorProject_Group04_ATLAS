"""
test_mcp.py — Tests for ATLAS MCP server and adapter.
"""

import asyncio
import pytest
from conftest import FakeComputer, ScriptedModel
from langchain_core.messages import AIMessage

from major_browser_agent.core import AtlasCore, TaskResult
from major_browser_agent.executor import Executor
from major_browser_agent.mcp import AtlasMCPAdapter, create_mcp_server


def _make_core(computer, responses, policy=None):
    model = ScriptedModel(responses)
    executor = Executor(computer=computer, model=model)
    return AtlasCore(
        computer=computer,
        executor=executor,
        model=model,
        policy=policy,
    )


@pytest.mark.anyio
async def test_mcp_server_exposes_only_high_level_tool():
    """Verify external orchestrator ONLY sees atlas_run and NEVER low-level tools."""
    server = create_mcp_server()
    tools = await server.list_tools()
    tool_names = [t.name for t in tools]

    assert tool_names == ["atlas_run"]
    # Explicitly check that low-level executor tools are not exposed
    forbidden = [
        "click_at",
        "type_into",
        "scroll",
        "navigate",
        "switch_to_tab",
        "drag_and_drop",
    ]
    for f in forbidden:
        assert f not in tool_names


@pytest.mark.anyio
async def test_mcp_atlas_run_basic_task():
    """Test 1: Basic browser task via MCP."""
    computer = FakeComputer()
    core = _make_core(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "navigate",
                        "args": {"url": "https://openai.com"},
                        "id": "1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task_complete",
                        "args": {"summary": "Navigated to OpenAI"},
                        "id": "2",
                    }
                ],
            ),
        ],
    )
    adapter = AtlasMCPAdapter(core=core)
    server = create_mcp_server(adapter=adapter)

    result = await server.call_tool("atlas_run", {"task": "Open OpenAI"})
    assert not result.is_error

    # In mcp 2.x, structured_content or content holds the response
    payload = result.structured_content
    # payload is either the dict directly or wrapped
    if "result" in payload and isinstance(payload["result"], dict):
        data = payload["result"]
    else:
        data = payload

    assert data["status"] == "success"
    assert data["summary"] == "Navigated to OpenAI"
    assert data["final_url"] == "https://openai.com"
    assert data["verified"] is False  # Verification honest reporting


@pytest.mark.anyio
async def test_mcp_atlas_run_multi_step_task():
    """Test 2: Multi-step browser task through MCP."""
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
                        "name": "type_into",
                        "args": {"target": "search", "text": "OpenAI"},
                        "id": "2",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "click_at", "args": {"x": 500, "y": 500}, "id": "3"}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task_complete",
                        "args": {
                            "summary": "Searched Google for OpenAI and clicked first result"
                        },
                        "id": "4",
                    }
                ],
            ),
        ],
    )
    adapter = AtlasMCPAdapter(core=core)
    server = create_mcp_server(adapter=adapter)

    result = await server.call_tool(
        "atlas_run",
        {
            "task": "Search Google for OpenAI and open first result",
            "max_iterations": 10,
        },
    )
    assert not result.is_error

    data = result.structured_content.get("result", result.structured_content)
    assert data["status"] == "success"
    assert "Searched Google" in data["summary"]
    # Computer executed internal steps
    executed_action_names = [a[0] for a in computer.actions]
    assert "navigate" in executed_action_names
    assert "click_at" in executed_action_names


@pytest.mark.anyio
async def test_mcp_approval_gate_preserved_and_respected():
    """Test 3: Approval-gated task through MCP. External orchestrator cannot bypass safety."""
    computer = FakeComputer()
    approvals_requested = []

    def gate_approver(action: str, detail: str) -> bool:
        approvals_requested.append(action)
        return False  # Deny risky tool

    core = _make_core(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "click_at", "args": {"x": 600, "y": 600}, "id": "r1"}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "needs_clarification",
                        "args": {"question": "Click was denied by safety gate"},
                        "id": "r2",
                    }
                ],
            ),
        ],
    )
    adapter = AtlasMCPAdapter(core=core, approval_handler=gate_approver)
    server = create_mcp_server(adapter=adapter)

    result = await server.call_tool("atlas_run", {"task": "Click submit payment"})
    assert not result.is_error

    data = result.structured_content.get("result", result.structured_content)
    assert len(approvals_requested) == 1
    assert approvals_requested[0] == "click_at"
    assert data["status"] == "needs_clarification"
    # The dangerous action was NOT executed
    assert not any(a[0] == "click_at" for a in computer.actions)


@pytest.mark.anyio
async def test_mcp_failure_reported_honestly():
    """Test 4: Structured failure returned rather than falsely claiming success."""
    computer = FakeComputer(fail_on={"navigate"})
    core = _make_core(
        computer,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "navigate",
                        "args": {"url": "https://unreachable-domain-xyz.local"},
                        "id": "err1",
                    }
                ],
            ),
            AIMessage(content="Failed to navigate to unreachable domain."),
        ],
    )
    adapter = AtlasMCPAdapter(core=core)
    server = create_mcp_server(adapter=adapter)

    result = await server.call_tool("atlas_run", {"task": "Go to unreachable site"})
    assert not result.is_error

    data = result.structured_content.get("result", result.structured_content)
    assert data["status"] == "failed"
    assert data["verified"] is False
