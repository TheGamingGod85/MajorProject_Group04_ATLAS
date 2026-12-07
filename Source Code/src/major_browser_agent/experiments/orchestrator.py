"""
orchestrator.py — External Orchestrator experiment.

Implements an external orchestrator LLM that has access to high-level tools,
including ATLAS's `atlas_run` MCP tool. Demonstrates:
    External LLM → MCP → ATLAS Core → Executor → Computer → Result → External LLM
"""

from __future__ import annotations

import json
from typing import Any, Optional

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from ..mcp import create_mcp_server, AtlasMCPAdapter

ORCHESTRATOR_SYSTEM_PROMPT = """\
You are a high-level AI Orchestrator.
You help users accomplish complex goals across multiple systems.
When a user goal requires web or computer automation, you MUST delegate it
to the ATLAS Computer Use runtime using the `atlas_run` tool.
Do NOT attempt to execute low-level browser actions yourself — you only have
access to high-level tools.
Once ATLAS returns its structured result, inspect the outcome and formulate a
clear, helpful response for the user.
"""


class AtlasRunArgs(BaseModel):
    task: str = Field(
        ..., description="High-level computer automation task description"
    )
    environment: str = Field(default="browser", description="Execution environment")


class ExternalOrchestrator:
    """
    High-level orchestrator agent that uses ATLAS Core via its MCP interface.
    """

    def __init__(
        self,
        model: BaseChatModel,
        adapter: Optional[AtlasMCPAdapter] = None,
    ):
        self._model = model
        self._adapter = adapter or AtlasMCPAdapter()
        self._mcp_server = create_mcp_server(self._adapter)
        self._tools = self._build_tools()
        self._model_with_tools = self._model.bind_tools(self._tools)
        self.trace: list[dict[str, Any]] = []

    def _build_tools(self) -> list:
        orchestrator = self

        @tool(args_schema=AtlasRunArgs)
        def atlas_run(task: str, environment: str = "browser") -> str:
            """
            Delegate a computer-use task to the ATLAS runtime via MCP.
            Returns structured JSON containing status, summary, and details.
            """
            # Call MCP adapter
            res = orchestrator._adapter.run_task(task=task, environment=environment)
            orchestrator.trace.append(
                {
                    "event": "mcp_tool_call",
                    "tool": "atlas_run",
                    "args": {"task": task, "environment": environment},
                    "result": res,
                }
            )
            return json.dumps(res, indent=2)

        return [atlas_run]

    def chat(self, user_message: str) -> dict[str, Any]:
        """
        Run the orchestrator loop:
            1. User message
            2. Orchestrator decides tool call
            3. Call atlas_run via MCP
            4. Synthesize final answer
        """
        messages: list[BaseMessage] = [
            SystemMessage(content=ORCHESTRATOR_SYSTEM_PROMPT),
            HumanMessage(content=user_message),
        ]

        # 1. Orchestrator LLM invocation
        response = self._model_with_tools.invoke(messages)
        messages.append(response)

        tool_calls_made = []
        if response.tool_calls:
            for tc in response.tool_calls:
                name = tc["name"]
                args = tc["args"]
                tool_calls_made.append({"name": name, "args": args})

                # Invoke the tool
                if name == "atlas_run":
                    res_str = self._tools[0].invoke(args)
                else:
                    res_str = json.dumps(
                        {"status": "failed", "error": f"Unknown tool {name}"}
                    )

                messages.append(
                    ToolMessage(
                        content=res_str,
                        tool_call_id=tc["id"],
                    )
                )

            # 2. Final response from orchestrator LLM after receiving tool output
            final_response = self._model_with_tools.invoke(messages)
            messages.append(final_response)
            answer = final_response.content or ""
        else:
            answer = response.content or ""

        return {
            "user_message": user_message,
            "tool_calls": tool_calls_made,
            "trace": list(self.trace),
            "final_response": answer,
        }
