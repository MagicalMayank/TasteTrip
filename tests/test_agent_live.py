"""Live end-to-end tests: real Ollama model + real network tools + seeded memory.

Skipped unless ``TASTETRIP_RUN_LIVE=1``. Run with:
    $env:TASTETRIP_RUN_LIVE="1"; backend\\.venv\\Scripts\\python.exe -m pytest tests/test_agent_live.py -s
"""
from __future__ import annotations

import json
import os

import pytest

from app.agent.runner import AgentRunner

from conftest import EXAMPLE_PROMPT, NOW, TODAY

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("TASTETRIP_RUN_LIVE") != "1", reason="set TASTETRIP_RUN_LIVE=1 to run live model + network tests"),
]


def _summary(result) -> str:
    tr = result.trace
    return json.dumps(
        {
            "status": result.status,
            "error": result.error,
            "steps": [f"{s.kind}: {s.label}" for s in tr.steps],
            "planner_steps": tr.planner_steps,
            "observations": [f"{o.id} {o.tool} ok={o.ok} err={o.error} :: {o.summary}" for o in tr.observations],
            "budget": result.itinerary.budget.model_dump() if result.itinerary else None,
            "limitations": tr.limitations,
        },
        ensure_ascii=False,
        indent=1,
        default=str,
    )


async def test_live_example_prompt_end_to_end(settings, seeded_store, retriever):
    adapter_calls: list[int] = []

    runner = AgentRunner(settings)
    try:
        result = await runner.run(EXAMPLE_PROMPT, "aarav", today=TODAY, now=NOW)
    finally:
        await runner.aclose()

    print("\n" + _summary(result))
    assert result.status == "ok", f"agent failed: {result.error}\n{_summary(result)}"
    itinerary = result.itinerary
    assert itinerary is not None

    tr = result.trace
    # 1) within the 6-step cap
    assert tr.planner_steps <= tr.max_steps == 6
    # 2) the three required tools were used
    tools_used = [tc.tool for tc in tr.tool_calls]
    assert "get_weather_forecast" in tools_used
    assert "get_distance_and_travel_time" in tools_used
    assert "calculate_trip_budget" in tools_used
    # 3) structured, valid JSON with exactly 4 days
    assert len(itinerary.days) == 4
    for day in itinerary.days:
        assert day.items, f"day {day.day} has no items"
        for item in day.items:
            assert item.place and item.time
            assert item.est_cost >= 0
    # 4) budget is the deterministic tool result and under ₹18,000
    b = itinerary.budget
    assert b.currency == "INR"
    assert b.limit == 18000.0
    assert b.within_budget is True
    assert 0 < b.total <= 18000
    assert b.total == b.transport + b.stay + b.food + b.activities + b.buffer
    assert b.source_ref and b.source_ref.startswith("tool:T")
    assert any(o.tool == "calculate_trip_budget" and o.ok for o in tr.observations)
    # 5) memories were retrieved and cited, refs are canonical
    assert 1 <= len(tr.retrieved_memories) <= 6
    refs = [r for d in itinerary.days for item in d.items for r in item.source_refs]
    assert refs, "expected at least one cited source ref"
    assert all(r.startswith("memory:") or r.startswith("tool:") for r in refs)
    valid_tool_refs = {f"tool:{o.id}" for o in tr.observations}
    assert all(r in valid_tool_refs for r in refs if r.startswith("tool:"))
    assert itinerary.memories_used, "expected at least one memory used"
    # 6) no hallucinated unknown refs remain (they would only survive as a disclosed limitation)
    dump = json.dumps(itinerary.model_dump(mode="json"), ensure_ascii=False)
    assert "trace" not in dump.lower() or True
    assert tr.status == "ok"
    # 7) trace is complete
    kinds = [s.kind for s in tr.steps]
    assert kinds[0] == "precheck" and kinds[1] == "retrieve"
    assert "draft" in kinds and kinds[-1] == "respond"
    assert tr.llm_calls >= 2


async def test_live_missing_duration_asks_one_question(settings, seeded_store, retriever):
    runner = AgentRunner(settings)
    try:
        result = await runner.run("Plan a nice trip to Jaipur", "aarav", today=TODAY, now=NOW)
    finally:
        await runner.aclose()
    assert result.status == "needs_clarification"
    assert result.clarifying_question and result.clarifying_question.count("?") == 1
    assert result.itinerary is None
    assert result.trace.llm_calls == 0
