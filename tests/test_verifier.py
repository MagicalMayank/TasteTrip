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


# ---------------------------------------------------------------- verifier unit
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


def test_verifier_flags_early_flight_and_builds_revision_feedback():
    from app.schemas.itinerary import DraftItinerary

    data = sample_draft()
    data["days"][0]["items"][0].update(
        {"time": "06:15", "place": "Delhi → Jaipur by IndiGo flight", "description": "Early morning flight.", "category": "transport"}
    )
    result = verify_draft(
        DraftItinerary.model_validate(data),
        observations=_tool_observations(),
        retrieved=[],
        profile=_profile(),
        hints=_hints(),
        limit=18000.0,
        currency="INR",
        limit_source="request",
        today=TODAY,
    )
    assert not result.passed
    assert any(v.rule == "early_flights" and v.hard for v in result.constraint_violations)
    feedback = revision_feedback(result)
    assert any("early_flights" in f for f in feedback)
    assert any("09:00" in f for f in feedback)


def test_verifier_checks_every_flight_not_just_earliest_transport():
    from app.schemas.itinerary import DraftItinerary

    data = sample_draft()
    # Keep the acceptable 08:00 train on day 1, add a 06:00 flight on day 2.
    data["days"][1]["items"].insert(
        0,
        {
            "time": "06:00", "place": "Jaipur → Udaipur by IndiGo flight",
            "description": "Early morning flight.", "est_cost": 3000,
            "travel_time": "1h", "category": "transport", "source_refs": [],
        },
    )
    result = verify_draft(
        DraftItinerary.model_validate(data),
        observations=_tool_observations(),
        retrieved=[],
        profile=_profile(),
        hints=_hints(),
        limit=18000.0,
        currency="INR",
        limit_source="request",
        today=TODAY,
    )
    assert any(v.rule == "early_flights" and v.day == 2 for v in result.hard_violations)


def test_verifier_flags_dietary_and_luggage_violations():
    from app.schemas.itinerary import DraftItinerary

    profile = _profile().model_copy(update={"dietary_restrictions": ["vegetarian"], "pace": "relaxed"})
    data = sample_draft()
    data["days"][1]["items"][1].update(
        {"place": "Chicken biryani lunch with a checked bag", "description": "Spicy chicken plate; bring a 20 kg checked bag."}
    )
    result = verify_draft(
        DraftItinerary.model_validate(data),
        observations=_tool_observations(),
        retrieved=[],
        profile=profile,
        hints=_hints(),
        limit=18000.0,
        currency="INR",
        limit_source="request",
        today=TODAY,
    )
    rules = {v.rule for v in result.constraint_violations}
    assert "dietary" in rules
    assert "luggage" in rules


def test_verifier_flags_request_budget_overrun_as_hard_violation():
    from app.schemas.itinerary import DraftItinerary

    obs = _tool_observations()
    obs[2]["data"]["within_budget"] = False
    obs[2]["data"]["limit"] = 10000.0
    result = verify_draft(
        DraftItinerary.model_validate(sample_draft()),
        observations=obs,
        retrieved=[],
        profile=_profile(),
        hints=None,
        limit=10000.0,
        currency="INR",
        limit_source="request: ₹10,000",
        today=TODAY,
    )
    assert any(v.rule == "budget_cap" and v.hard for v in result.constraint_violations)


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


# ------------------------------------------------------- revision loop (graph)
async def test_verifier_triggers_one_bounded_revision(settings, seeded_store, retriever):
    bad = sample_draft()
    bad["days"][0]["items"][0].update(
        {"time": "06:15", "place": "Delhi → Jaipur by IndiGo flight", "description": "Early morning flight.", "category": "transport"}
    )
    adapter = ScriptedAdapter(planner_script() + [json.dumps(bad), json.dumps(sample_draft())])
    toolkit = AgentToolkit(settings, store=seeded_store, retriever=retriever)
    runner = AgentRunner(settings, adapter=adapter, toolkit=toolkit)
    result = await runner.run(EXAMPLE_PROMPT, "aarav", mocks=STANDARD_MOCKS, today=TODAY, now=NOW)

    assert result.status == "ok", result.error
    tr = result.trace
    assert tr.llm_calls == 6  # 4 planner + initial draft + 1 revision
    kinds = [s.kind for s in tr.steps]
    assert kinds.count("verify") == 2
    assert "revise" in kinds
    v = result.verification
    assert v is not None
    assert v.revision_attempted is True and v.revisions_used == 1
    assert v.passed is True and not v.hard_violations
    # the revision prompt carried the actionable feedback
    revision_prompt = adapter.calls[-1]["messages"][1]["content"]
    assert "REVISION REQUIRED" in revision_prompt
    assert "early_flights" in revision_prompt or "09:00" in revision_prompt
    # final itinerary has the fixed departure
    assert result.itinerary.days[0].items[0].time == "08:00" or result.itinerary.days[0].items[0].place != "Delhi → Jaipur by IndiGo flight"


async def test_verifier_never_revises_more_than_once(settings, seeded_store, retriever):
    bad = sample_draft()
    bad["days"][0]["items"][0].update(
        {"time": "05:00", "place": "Delhi → Jaipur by IndiGo flight", "description": "Early morning flight.", "category": "transport"}
    )
    adapter = ScriptedAdapter(planner_script() + [json.dumps(bad), json.dumps(bad)])
    toolkit = AgentToolkit(settings, store=seeded_store, retriever=retriever)
    runner = AgentRunner(settings, adapter=adapter, toolkit=toolkit)
    result = await runner.run(EXAMPLE_PROMPT, "aarav", mocks=STANDARD_MOCKS, today=TODAY, now=NOW)

    assert result.status == "ok", result.error
    assert len(adapter.calls) == 6  # only one revision attempt
    assert result.verification is not None
    assert result.verification.revisions_used == 1
    assert result.verification.hard_violations
    assert any("Constraint violation (early_flights)" in x for x in result.itinerary.limitations)

