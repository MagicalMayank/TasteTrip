"""Explicit LangGraph state for one trip-planning run (all values are JSON-safe dumps)."""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    status: str  # running | ok | needs_clarification | refused | error
    next_route: str
    clarifying_question: str | None
    refusal_reason: str | None
    error: str | None

    retrieved: list[dict[str, Any]]  # RetrievedMemory dumps incl. "ref" (M1..M6)
    conflicts: list[dict[str, Any]]  # MemoryConflict dumps

    planner_messages: list[dict[str, str]]
    planner_decisions: list[dict[str, Any]]
    pending_decision: dict[str, Any] | None
    pending_observation: dict[str, Any] | None

    step_count: int
    tool_calls: list[dict[str, Any]]  # ToolCallRecord dumps
    observations: list[dict[str, Any]]  # Observation dumps
    memory_obs_llm: dict[str, str]  # observation id -> ref-annotated memory text for the LLM

    draft_raw: str | None
    draft_repairs: int
    draft: dict[str, Any] | None  # DraftItinerary dump
    previous_draft: dict[str, Any] | None
    itinerary: dict[str, Any] | None  # final Itinerary dump
    verification: dict[str, Any] | None  # VerificationResult dump

    revision_attempts: int
    revision_feedback: list[str]

    limitations: list[str]
    trace_steps: list[dict[str, Any]]  # TraceStep dumps
    usage: dict[str, Any]
    latency_breakdown: dict[str, float]
    nudge_count: int
