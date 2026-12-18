"""Phase 3: deterministic verifier + memory conflict resolution (offline)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from app.agent.runner import AgentRunner
from app.agent.verifier import revision_feedback, verify_draft
from app.memory.safety import resolve_memory_conflicts
from app.schemas.memory import MemoryType, RetrievedMemory
from app.schemas.profile import UserProfile
from app.tools.registry import AgentToolkit

from conftest import (
    EXAMPLE_PROMPT,
    NOW,
    STANDARD_MOCKS,
    TODAY,
    ScriptedAdapter,
    planner_script,
    sample_draft,
)


def _obs(obs_id: str, tool: str, data: dict, summary: str = "ok") -> dict:
    return {"id": obs_id, "tool": tool, "ok": True, "data": data, "summary": summary, "args": {}}


def _tool_observations() -> list[dict]:
    from app.schemas.tools import BudgetArgs
    from app.tools.budget import compute_budget

    b = compute_budget(
        BudgetArgs(
            currency="INR", transport=5600, stay_per_night=1900, nights=3,
            food_per_day=800, days=4, activities=700, buffer_pct=8, limit=18000,
        )
    )
    return [
        _obs("T1", "get_weather_forecast", {"city": "Jaipur", "averages": {"tmin_c": 8.1, "tmax_c": 22.4, "precip_mm_per_day": 0.3}}),
        _obs("T2", "get_distance_and_travel_time", {"origin": "Delhi", "destination": "Jaipur", "road_distance_km": 281.0, "road_duration_text": "5h 12m"}),
        _obs("T3", "calculate_trip_budget", b),
    ]


def _profile() -> UserProfile:
    return UserProfile(
        user_id="aarav", display_name="Aarav", home_city="Delhi", currency="INR", daily_budget=4500,
        dislikes=["early-flights", "crowds", "long-drives", "tourist-traps"], luggage_style="carry-on",
        pace="balanced",
    )


def _hints():
    from app.agent.hints import extract_request_hints

    return extract_request_hints(EXAMPLE_PROMPT, _profile(), TODAY)


def test_verifier_passes_grounded_draft_and_verifies_claims():
    from app.schemas.itinerary import DraftItinerary

    draft = DraftItinerary.model_validate(sample_draft())
    result = verify_draft(
        draft,
        observations=_tool_observations(),
        retrieved=[{"ref": "M1", "memory_id": "aarav-it-udaipur-2024"}],
        profile=_profile(),
        hints=_hints(),
        limit=18000.0,
        currency="INR",
        limit_source="request",
        today=TODAY,
    )
    assert result.passed and not result.hard_violations
    assert result.total >= 4 and result.verified == result.total
    kinds = {c.kind for c in result.claims}
    assert {"weather", "distance", "budget"} <= kinds
    assert result.budget_matches_tool is True
    assert result.budget_recomputed is not None
    assert result.budget_recomputed.total == 16416.0
    assert result.unverified_claims == []

def test_verifier_marks_ungrounded_weather_when_tool_failed():
    from app.schemas.itinerary import DraftItinerary

    result = verify_draft(
        DraftItinerary.model_validate(sample_draft()),
        observations=[],
        retrieved=[],
        profile=_profile(),
        hints=None,
        limit=18000.0,
        currency="INR",
        today=TODAY,
    )
    assert any(c.kind == "weather" and not c.verified for c in result.unverified_claims)
    assert any(c.kind == "budget" and not c.verified for c in result.unverified_claims)
    # Unverified claims are disclosed, not silently removed.
    assert result.unverified_claims

