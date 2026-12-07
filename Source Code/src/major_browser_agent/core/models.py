"""
models.py — Data models for ATLAS Core.
"""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

TaskStatus = Literal["success", "failed", "needs_clarification", "stopped", "running"]
VerificationStatus = Literal["verified", "failed", "inconclusive"]


class TaskOptions(BaseModel):
    """Options for executing a task via ATLAS Core."""

    max_iterations: int = Field(
        default=10, description="Maximum iterations for the browser executor loop"
    )
    timeout_seconds: float = Field(
        default=300.0, description="Overall timeout in seconds"
    )
    environment: str = Field(
        default="browser", description="Target environment ('browser' supported)"
    )
    auto_approve: bool = Field(
        default=False, description="Auto-approve risky actions if permitted by policy"
    )


class TaskResult(BaseModel):
    """Structured result returned by ATLAS Core execution."""

    status: Literal["success", "failed", "needs_clarification", "stopped"] = Field(
        ..., description="Execution status outcome"
    )
    summary: str = Field(
        ..., description="Human-readable summary of what was accomplished or observed"
    )
    milestones: list[str] = Field(
        default_factory=list, description="Milestones achieved during execution"
    )
    final_url: str = Field(
        default="", description="Final URL of the active browser page"
    )
    tabs: list[dict] = Field(
        default_factory=list, description="List of open tabs at the end of execution"
    )
    clarification_question: Optional[str] = Field(
        default=None, description="Question asked if needs_clarification was triggered"
    )
    verified: bool = Field(
        default=False,
        description="Whether the task outcome was independently verified by a verifier",
    )
    verification_status: VerificationStatus = Field(
        default="inconclusive",
        description="Independent verification outcome: verified, failed or inconclusive",
    )
    verification_details: Optional[str] = Field(
        default=None, description="Details or reasoning regarding verification status"
    )
    error: Optional[str] = Field(
        default=None, description="Error message if execution failed"
    )
    steps_executed: int = Field(default=0, description="Number of actions executed")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional telemetry or runtime metadata"
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a dictionary."""
        return self.model_dump()
