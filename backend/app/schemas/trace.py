"""Trace records: everything the agent did, in order (used by CLI, SSE, demo replay)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.itinerary import Itinerary
from app.schemas.memory import MemoryConflict, RetrievedMemory
from app.schemas.tools import Observation, ToolCallRecord
from app.schemas.verification import VerificationResult

TraceStepKind = Literal[
    "precheck", "retrieve", "plan", "tool_call", "observe", "draft", "verify", "revise", "respond", "clarify", "refuse"
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TraceStep(BaseModel):
    index: int
    kind: TraceStepKind
    label: str
    detail: str = ""
    started_at: datetime = Field(default_factory=_utcnow)
    latency_ms: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)


class Trace(BaseModel):
    run_id: str
    created_at: datetime = Field(default_factory=_utcnow)
    model: str
    prompt: str
    user_id: str
    today: str = ""
    status: Literal["ok", "needs_clarification", "refused", "error"] = "ok"
    steps: list[TraceStep] = Field(default_factory=list)
    planner_steps: int = 0
    max_steps: int = 6
    planner_decisions: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_memories: list[RetrievedMemory] = Field(default_factory=list)
    memory_conflicts: list[MemoryConflict] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    observations: list[Observation] = Field(default_factory=list)
    verification: VerificationResult | None = None
    itinerary: Itinerary | None = None
    clarifying_question: str | None = None
    refusal_reason: str | None = None
    error: str | None = None
    limitations: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    latency_breakdown: dict[str, float] = Field(default_factory=dict)
    token_usage: dict[str, int] = Field(default_factory=dict)
    llm_calls: int = 0


class AgentResult(BaseModel):
    status: Literal["ok", "needs_clarification", "refused", "error"] = "ok"
    clarifying_question: str | None = None
    refusal_reason: str | None = None
    error: str | None = None
    itinerary: Itinerary | None = None
    verification: VerificationResult | None = None
    trace: Trace
