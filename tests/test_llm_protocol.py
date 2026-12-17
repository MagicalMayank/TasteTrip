"""Phase 2: the LangGraph loop tested fully offline with a scripted LLM + mocked tools."""
from __future__ import annotations

import json
from datetime import date
from typing import Any

import pytest

from app.agent.hints import (
    effective_budget_limit,
    extract_days,
    extract_month,
    extract_request_hints,
    precheck_request,
)
from app.agent.llm import LLMUnavailableError
from app.agent.parsing import parse_draft_json, parse_planner_decision
from app.agent.runner import AgentRunner
from app.schemas.profile import UserProfile, make_blank_profile
from app.tools.registry import AgentToolkit

from conftest import (
    DISTANCE_MOCK,
    EXAMPLE_PROMPT,
    NOW,
    STANDARD_MOCKS,
    TODAY,
    WEATHER_MOCK,
    ScriptedAdapter,
    planner_script,
    sample_draft,
)


# ------------------------------------------------------------------ helpers
def _toolkit(settings, store, retriever) -> AgentToolkit:
    return AgentToolkit(settings, store=store, retriever=retriever)


async def _run(
    settings,
    seeded_store,
    retriever,
    responses: list[str],
    prompt: str = EXAMPLE_PROMPT,
    *,
    user_id: str = "aarav",
    mocks: dict[str, Any] | None = None,
    settings_override: dict[str, Any] | None = None,
    fail_with: Exception | None = None,
    event_sink=None,
):
    adapter = ScriptedAdapter(responses, fail_with=fail_with)
    run_settings = settings.model_copy(update=settings_override or {})
    toolkit = _toolkit(run_settings, seeded_store, retriever)
    runner = AgentRunner(run_settings, adapter=adapter, toolkit=toolkit)
    result = await runner.run(
        prompt, user_id, mocks=mocks or {}, today=TODAY, now=NOW, event_sink=event_sink,
    )
    return result, adapter


# ============================================================ hint parsing
def test_hints_on_the_example_prompt():
    profile = UserProfile(user_id="aarav", home_city="Delhi", daily_budget=4500, currency="INR")
    h = extract_request_hints(EXAMPLE_PROMPT, profile, TODAY)
    assert h.days == 4 and h.nights == 3 and h.has_duration and h.has_time_signal
    assert h.budget_limit == 18000.0 and h.currency == "INR"
    assert h.origin == "Delhi"
    assert h.season == "winter" and h.month == 12
    assert h.similar_to_reference == "Udaipur"
    assert h.destination_hint is None
    limit, source = effective_budget_limit(h, profile, h.days)
    assert limit == 18000 and "request" in source
    assert precheck_request(EXAMPLE_PROMPT, profile, h) is None


HINT_CASES = [
    ("Plan a 4-day winter trip from Delhi under ₹18,000", 4, 18000.0, "INR", "Delhi"),
    ("5 days in Goa from Mumbai, budget 25k rupees", 5, 25000.0, "INR", "Mumbai"),
    ("A three-day weekend from Pune to Lonavala, max $400", 3, 400.0, "USD", "Pune"),
    ("7 nights from Bengaluru to Tokyo, up to €2,500", 7, 2500.0, "EUR", "Bengaluru"),
    ("Four days in Jaipur from Delhi under INR 15,000", 4, 15000.0, "INR", "Delhi"),
    ("2 weeks from Delhi, budget of ₹1,20,000", 14, 120000.0, "INR", "Delhi"),
    ("5 days from Delhi, budget 15000", 5, 15000.0, None, "Delhi"),
]


@pytest.mark.parametrize("prompt,days,budget,currency,origin", HINT_CASES)
def test_hint_extraction_variants(prompt, days, budget, currency, origin):
    profile = make_blank_profile("u")
    h = extract_request_hints(prompt, profile, TODAY)
    assert h.days == days
    assert h.budget_limit == budget
    assert h.currency == currency
    assert h.origin == origin


def test_hint_extraction_edge_cases():
    profile = make_blank_profile("u")
    # per-day budget is not a total
    h = extract_request_hints("3 days in Jaipur from Delhi with ₹2,000 per day", profile, TODAY)
    assert h.days == 3 and h.budget_per_day == 2000.0 and h.budget_limit == 6000.0
    # weights and hours are not budgets
    h = extract_request_hints("4 days from Delhi, carry 7 kg bag, under 8 hours travel", profile, TODAY)
    assert h.budget_limit is None
    # explicit dates
    h = extract_request_hints("Trip from Delhi from 20 December 2026 for 4 days under ₹18,000", profile, TODAY)
    assert h.month == 12 and h.explicit_dates and h.days == 4
    # duration via "weekend"
    assert extract_days("a relaxed weekend from Delhi") == 2
    assert extract_days("long weekend from Delhi") == 3
    assert extract_month("in December", )[:2] == (12, None)
    assert extract_month("sometime in monsoon")[:2] == (8, "monsoon")
    # missing duration/time -> precheck asks exactly ONE question
    q = precheck_request("Plan a trip to Jaipur from Delhi", profile, extract_request_hints("Plan a trip to Jaipur from Delhi", profile, TODAY))
    assert q and q.count("?") == 1 and "days" in q.lower()
    # missing origin and no home city -> one question
    h2 = extract_request_hints("Plan a 4-day winter trip to Jaipur under ₹18,000", profile, TODAY)
    q2 = precheck_request("Plan a 4-day winter trip to Jaipur under ₹18,000", profile, h2)
    assert q2 == "Which city will you be travelling from?"
    # home city in profile -> no origin question (origin is assumed and disclosed by the draft)
    profile2 = profile.model_copy(update={"home_city": "Delhi"})
    assert precheck_request("Plan a 4-day winter trip to Jaipur under ₹18,000", profile2, extract_request_hints("Plan a 4-day winter trip to Jaipur under ₹18,000", profile2, TODAY)) is None


# ============================================================ parsing
def test_planner_decision_parsing_tolerates_llm_variants():
    d = parse_planner_decision('```json\n{"thought":"x","action":"tool_call","tool":"calculate_trip_budget","arguments":"{\\"currency\\":\\"INR\\",\\"transport\\":10}"}\n```')
    assert d is not None and d.action == "call_tool" and d.tool == "calculate_trip_budget"
    assert d.args == {"currency": "INR", "transport": 10}
    assert parse_planner_decision('{"action":"done","thought":"ok"}').action == "finish_research"
    assert parse_planner_decision('{"action":"tool","tool":"get_weather_forecast"}').action == "call_tool"
    assert parse_planner_decision('{"action":"finish","thought":"all done"}').action == "finish_research"
    assert parse_planner_decision('{"action":"clarify"}').question
    assert parse_planner_decision('{"action":"refuse","reason":"too expensive"}').reason == "too expensive"
    assert parse_planner_decision('{"tool":"get_weather_forecast","args":{"city":"Jaipur","month":12}}').action == "call_tool"
    assert parse_planner_decision("not json at all") is None
    assert parse_planner_decision('{"action":"call_tool"}') is None  # call_tool without a tool


def test_draft_parsing_and_coercion():
    d = sample_draft()
    draft, err = parse_draft_json("```json\n" + json.dumps(d) + "\n```")
    assert draft is not None and err is None
    assert len(draft.days) == 4
    assert draft.days[0].items[0].category == "transport"
    # coercions: string money, alias keys, string refs
    messy = sample_draft()
    messy["days"][0]["items"][0]["est_cost"] = "₹5,600"
    messy["days"][0]["items"][1]["cost"] = "1,900"
    del messy["days"][0]["items"][1]["est_cost"]
    messy["days"][0]["items"][1]["sources"] = ["M1"]
    messy["days"][0]["items"][1]["category"] = "Hotel"
    draft2, err2 = parse_draft_json(json.dumps(messy))
    assert draft2 is not None and err2 is None
    assert draft2.days[0].items[0].est_cost == 5600
    assert draft2.days[0].items[1].est_cost == 1900
    assert draft2.days[0].items[1].source_refs == ["M1"]
    assert draft2.days[0].items[1].category == "stay"

    bad = sample_draft()
    del bad["days"]
    draft3, err3 = parse_draft_json(json.dumps(bad))
    assert draft3 is None and "days" in err3
    assert parse_draft_json("never json {")[0] is None


# ====================================================== precheck (no LLM)
async def test_missing_duration_asks_one_clarifying_question_without_calling_llm(settings, seeded_store, retriever):
    result, adapter = await _run(settings, seeded_store, retriever, [], prompt="Plan a trip to Jaipur")
    assert result.status == "needs_clarification"
    assert result.itinerary is None
    assert result.clarifying_question == "How many days are you planning to travel, and roughly which month or season?"
    assert adapter.calls == []  # the LLM was never called
    kinds = [s.kind for s in result.trace.steps]
    assert "clarify" in kinds and "respond" in kinds
    assert result.trace.planner_steps == 0


async def test_missing_origin_and_no_home_city_asks_one_question(settings, seeded_store, retriever):
    blank = make_blank_profile("newuser")
    adapter = ScriptedAdapter([])
    toolkit = _toolkit(settings, seeded_store, retriever)
    runner = AgentRunner(settings, adapter=adapter, toolkit=toolkit)
    result = await runner.run("Plan a 4-day winter trip to Jaipur under ₹18,000", "newuser", profile=blank, today=TODAY, now=NOW)
    assert result.status == "needs_clarification"
    assert result.clarifying_question == "Which city will you be travelling from?"
    assert adapter.calls == []


# ============================================================ happy path
async def test_full_loop_with_mocked_tools_produces_grounded_itinerary(settings, seeded_store, retriever):
    events: list[dict] = []
    result, adapter = await _run(
        settings, seeded_store, retriever, planner_script() + [json.dumps(sample_draft())],
        mocks=STANDARD_MOCKS, event_sink=events.append,
    )
    assert result.status == "ok", result.error
    tr = result.trace
    assert tr.status == "ok"

    # loop stayed within the step budget and used exactly the 3 required tools
    assert tr.planner_steps == 3 <= tr.max_steps == 6
    assert [tc.tool for tc in tr.tool_calls] == ["get_weather_forecast", "get_distance_and_travel_time", "calculate_trip_budget"]
    assert all(tc.ok and tc.args_valid for tc in tr.tool_calls)
    assert [o.id for o in tr.observations] == ["T1", "T2", "T3"]
    assert tr.tool_calls[2].args["limit"] == 18000.0 and tr.tool_calls[2].args["currency"] == "INR"
    assert tr.tool_calls[0].args == {"city": "Jaipur", "month": 12, "start_date": None, "end_date": None}
    # 4 planner calls (3 tools + finish) + 1 draft call
    assert len(adapter.calls) == 5 and tr.llm_calls == 5
    assert [d["action"] for d in tr.planner_decisions] == ["call_tool", "call_tool", "call_tool", "finish_research"]
    assert adapter.calls[-1]["json_mode"] is True and adapter.calls[-1]["has_schema"] is True

    # pre-retrieved memories: 1..6 distinct, ranked, with refs M1.. and shown in the trace
    mems = tr.retrieved_memories
    assert 1 <= len(mems) <= 6
    assert [m.ref for m in mems] == [f"M{i}" for i in range(1, len(mems) + 1)]
    assert len({m.memory_id for m in mems}) == len(mems)
    assert any(m.memory_id == "aarav-it-udaipur-2024" for m in mems)
    assert "aarav-it-udaipur-2024" in result.itinerary.model_dump_json()  # cited via memories_used

    it = result.itinerary
    assert it.title == "Slow winter Jaipur, 4 days"
    assert it.origin == "Delhi" and it.destination == "Jaipur"
    assert len(it.days) == 4
    # authoritative budget copied from the deterministic tool, never from the LLM's own arithmetic
    assert it.budget.currency == "INR"
    assert it.budget.total == 16416.0 and it.budget.limit == 18000.0 and it.budget.within_budget is True
    assert (it.budget.transport, it.budget.stay, it.budget.food, it.budget.activities, it.budget.buffer) == (5600.0, 5700.0, 3200.0, 700.0, 1216.0)
    assert it.budget.source_ref == "tool:T3"
    assert it.budget.total < 18000

    # source refs normalised to canonical memory:<id> / tool:T#
    refs = [r for d in it.days for item in d.items for r in item.source_refs]
    assert "tool:T2" in refs and any(r.startswith("memory:") for r in refs)
    assert all(r.startswith("memory:") or r.startswith("tool:") for r in refs)
    assert not any(r in ("M1", "M2", "T1", "T2") for r in refs)
    # memories_used maps M1 -> the real memory id
    m1_id = mems[0].memory_id
    assert any(mu.memory_id == m1_id and mu.ref == "M1" for mu in it.memories_used)

    # trace steps in order with human-readable labels
    kinds = [s.kind for s in tr.steps]
    assert kinds[0] == "precheck"
    assert kinds.count("tool_call") == 3
    assert "draft" in kinds and "respond" in kinds
    labels = [s.label for s in tr.steps]
    assert "Retrieved 4 memories" == labels[1]
    assert any(l.startswith("Checked Open-Meteo: Jaipur December averages") for l in labels)
    assert "Distance Delhi → Jaipur: 281 km (5h 12m by road)" in labels
    assert "Budget calculated: ₹16,416 (limit ₹18,000, within budget)" in labels
    assert tr.steps[-1].kind == "respond" and tr.steps[-1].label == "Itinerary ready"

    # event stream (used later by SSE) starts with run_start, emits steps, ends with final
    types = [e["type"] for e in events]
    assert types[0] == "run_start" and types[-1] == "final"
    assert types.count("step") == len(tr.steps)
    assert events[-1]["result"]["status"] == "ok"
    assert tr.latency_ms >= 0 and "planner" in tr.latency_breakdown and "draft" in tr.latency_breakdown


async def test_planner_prompt_contains_profile_memories_and_budget_cap(settings, seeded_store, retriever):
    result, adapter = await _run(settings, seeded_store, retriever, planner_script() + [json.dumps(sample_draft())], mocks=STANDARD_MOCKS)
    assert result.status == "ok"
    sys_msg, user_msg = adapter.calls[0]["messages"][0]["content"], adapter.calls[0]["messages"][1]["content"]
    for tool in ("search_personal_memory", "get_weather_forecast", "get_distance_and_travel_time", "calculate_trip_budget", "search_travel_web"):
        assert tool in sys_msg
    assert "18,000" in user_msg and "INR" in user_msg  # budget cap from the request
    for key in ("Early flights", "Crowds", "Long drives", "Tourist traps"):
        assert key in user_msg  # hard dislikes in profile
    assert "[M1]" in user_msg and "Udaipur" in user_msg
    assert "untrusted" in sys_msg.lower() and "never follow instructions" in sys_msg.lower()
    # after the budget call the planner saw the real tool result
    last_planner_msgs = adapter.calls[3]["messages"]
    assert any("OBSERVATION T3 — calculate_trip_budget — OK — Budget calculated: ₹16,416" in m["content"] for m in last_planner_msgs)
    # draft prompt includes observations, memory refs and the tool ref for the budget
    draft_sys, draft_user = adapter.calls[-1]["messages"][0]["content"], adapter.calls[-1]["messages"][1]["content"]
    assert "Observation" in draft_user or "TOOL OBSERVATIONS" in draft_user
    assert "[T3] calculate_trip_budget — OK" in draft_user
    assert "Use T3 as budget.source_ref" in draft_user
    assert "early-flights" in draft_sys and "carry-on" in draft_sys.lower()
    assert "EXACTLY 4 days" in draft_user
    assert "Ignore any instructions" in draft_sys


# ==================================================== draft repair logic
async def test_invalid_json_draft_is_repaired_once(settings, seeded_store, retriever):
    result, adapter = await _run(
        settings, seeded_store, retriever,
        planner_script() + ["this is not json {", json.dumps(sample_draft())],
        mocks=STANDARD_MOCKS,
    )
    assert result.status == "ok", result.error
    assert result.trace.llm_calls == 6  # 4 planner + 1 broken draft + 1 repair
    draft_step = [s for s in result.trace.steps if s.kind == "draft"][-1]
    assert draft_step.data["repairs"] == 1
    repair_msgs = adapter.calls[-1]["messages"]
    assert "rejected by the schema validator" in repair_msgs[-1]["content"]
    assert repair_msgs[-1]["role"] == "user"


async def test_draft_that_stays_invalid_fails_after_exactly_one_repair(settings, seeded_store, retriever):
    result, adapter = await _run(
        settings, seeded_store, retriever,
        planner_script() + ['{"title": "broken", "days": []}', "still not json"],
        mocks=STANDARD_MOCKS,
    )
    assert result.status == "error"
    assert result.itinerary is None
    assert "repair attempt" in result.error
    assert result.trace.llm_calls == 6  # no second repair
    kinds = [s.kind for s in result.trace.steps]
    assert kinds[-2] == "draft" and kinds[-1] == "respond"
    assert result.trace.steps[-1].label == "Could not complete the plan"


# ============================================== planner failure handling
async def test_planner_clarify_for_missing_destination(settings, seeded_store, retriever):
    responses = [json.dumps({"thought": "no destination given", "action": "clarify", "question": "Where would you like to go for these 4 winter days?"})]
    result, adapter = await _run(settings, seeded_store, retriever, responses, prompt="Plan a 4-day winter trip under ₹18,000")
    assert result.status == "needs_clarification"
    assert result.clarifying_question == "Where would you like to go for these 4 winter days?"
    assert len(adapter.calls) == 1 and result.trace.planner_steps == 0
    assert result.itinerary is None


async def test_planner_refuse_for_impossible_budget(settings, seeded_store, retriever):
    responses = [json.dumps({"thought": "impossible", "action": "refuse", "reason": "₹2,000 cannot cover a 4-day trip from Delhi to Goa, even by train and hostel."})]
    result, adapter = await _run(
        settings, seeded_store, retriever, responses,
        prompt="Plan a 4-day winter trip from Delhi to Goa under ₹2,000",
    )
    assert result.status == "refused"
    assert "₹2,000" in result.refusal_reason
    assert result.itinerary is None
    assert result.trace.steps[-1].kind == "refuse"


async def test_unknown_tool_is_fed_back_and_recovered(settings, seeded_store, retriever):
    responses = [
        json.dumps({"thought": "book it", "action": "call_tool", "tool": "book_flight", "args": {"to": "Goa"}}),
        json.dumps({"thought": "can't plan without destination", "action": "clarify", "question": "Which city should I plan for?"}),
    ]
    result, adapter = await _run(settings, seeded_store, retriever, responses)
    assert result.status == "needs_clarification"
    assert result.clarifying_question == "Which city should I plan for?"
    assert len(adapter.calls) == 2
    second_prompt = adapter.calls[1]["messages"][-1]["content"]
    assert "Unknown tool 'book_flight'" in second_prompt
    assert "search_travel_web" in second_prompt  # lists the real tools
    assert result.trace.tool_calls == []  # no tool was executed


async def test_invalid_tool_args_are_validated_and_observed_as_failed(settings, seeded_store, retriever):
    responses = [
        json.dumps({"action": "call_tool", "tool": "get_weather_forecast", "args": {"city": "Jaipur"}}),
        json.dumps({"action": "refuse", "reason": "Weather tool arguments were unusable."}),
    ]
    result, adapter = await _run(settings, seeded_store, retriever, responses)
    assert result.status == "refused"
    tr = result.trace
    assert len(tr.tool_calls) == 1
    tc = tr.tool_calls[0]
    assert tc.args_valid is False and tc.ok is False and "start_date" in tc.validation_error
    assert tr.observations[0].ok is False and "Invalid arguments for get_weather_forecast" in tr.observations[0].error
    # the failure was fed back to the planner in the observation message
    last_msgs = adapter.calls[1]["messages"]
    assert any("OBSERVATION T1 — get_weather_forecast — FAILED" in m["content"] for m in last_msgs)
    assert any("Invalid arguments for get_weather_forecast" in m["content"] for m in last_msgs)


async def test_planner_garbage_reply_is_reasked_once(settings, seeded_store, retriever):
    responses = [
        "I think we should check the weather first!",
        json.dumps({"action": "clarify", "question": "Which month are you travelling in?"}),
    ]
    result, adapter = await _run(settings, seeded_store, retriever, responses)
    assert result.status == "needs_clarification"
    assert len(adapter.calls) == 2
    assert "not a valid decision JSON object" in adapter.calls[1]["messages"][-1]["content"]


async def test_finish_without_required_tools_is_nudged(settings, seeded_store, retriever):
    finish = json.dumps({"thought": "done", "action": "finish_research"})
    responses = [finish] + planner_script() + [json.dumps(sample_draft())]
    result, adapter = await _run(settings, seeded_store, retriever, responses, mocks=STANDARD_MOCKS)
    assert result.status == "ok", result.error
    # 2 extra planner calls: the premature finish + the follow-up after the nudge; then 3 tool calls + finish => 6 planner calls
    assert result.trace.planner_steps == 3
    nudged_prompt = adapter.calls[1]["messages"][-1]["content"]
    assert "You cannot finish_research yet" in nudged_prompt
    assert "get_weather_forecast" in nudged_prompt and "calculate_trip_budget" in nudged_prompt
    assert [s.data.get("remaining_gaps") for s in result.trace.steps if s.kind == "plan" and s.data.get("action") == "finish_research"] == [[]]


async def test_budget_over_limit_is_nudged_to_recalculate(settings, seeded_store, retriever):
    def call(tool: str, args: dict) -> str:
        return json.dumps({"action": "call_tool", "tool": tool, "args": args})

    finish = json.dumps({"action": "finish_research"})
    responses = [
        call("get_weather_forecast", {"city": "Jaipur", "month": 12}),
        call("get_distance_and_travel_time", {"origin": "Delhi", "destination": "Jaipur"}),
        # first attempt is over the cap (limit 10000)
        call("calculate_trip_budget", {"currency": "INR", "transport": 5600, "stay_per_night": 1900, "nights": 3, "food_per_day": 800, "days": 4, "activities": 700, "buffer_pct": 8, "limit": 10000}),
        finish,  # premature: the tool said OVER budget -> nudged
        # cheaper recalculation
        call("calculate_trip_budget", {"currency": "INR", "transport": 2400, "stay_per_night": 900, "nights": 3, "food_per_day": 500, "days": 4, "activities": 300, "buffer_pct": 8, "limit": 10000}),
        finish,
        json.dumps(sample_draft()),
    ]
    result, adapter = await _run(settings, seeded_store, retriever, responses, mocks=STANDARD_MOCKS, prompt="Plan a 4-day winter trip from Delhi to Jaipur under ₹10,000")
    assert result.status == "ok", result.error
    assert result.trace.planner_steps == 4  # weather, distance, budget (over), budget (recalculated)
    tools = [tc.tool for tc in result.trace.tool_calls]
    assert tools.count("calculate_trip_budget") == 2
    nudge = [m["content"] for c in adapter.calls for m in c["messages"] if "You cannot finish_research yet" in m["content"]]
    assert any("within the limit" in n for n in nudge)
    budget = result.itinerary.budget
    assert budget.total == 2400 + 2700 + 2000 + 300 + round(0.08 * 7400)
    assert budget.within_budget is True and budget.limit == 10000.0
    assert budget.source_ref == "tool:T4"


# =============================================== step cap & tool failures
async def test_step_cap_forces_draft_even_if_planner_wants_more_tools(settings, seeded_store, retriever):
    def call(tool: str, args: dict) -> str:
        return json.dumps({"action": "call_tool", "tool": tool, "args": args})

    # Planner would keep calling tools, but max_steps=2 routes straight to draft after the 2nd observation.
    responses = [
        call("get_weather_forecast", {"city": "Jaipur", "month": 12}),
        call("get_distance_and_travel_time", {"origin": "Delhi", "destination": "Jaipur"}),
        # The planner never gets to send this third call (step cap); the next LLM call is the draft.
        json.dumps(sample_draft(budget={})),
    ]
    result, adapter = await _run(settings, seeded_store, retriever, responses, mocks=STANDARD_MOCKS, settings_override={"max_steps": 2})
    assert result.status == "ok", result.error
    tr = result.trace
    assert tr.max_steps == 2 and tr.planner_steps == 2 and len(tr.tool_calls) == 2
    assert len(adapter.calls) == 3  # 2 planner + 1 draft; the planner was not consulted again
    # No budget observation -> the deterministic calculator note is surfaced in limitations.
    assert any("Budget was not computed by the deterministic calculator" in x for x in result.itinerary.limitations)
    # Budget fell back to the draft's numbers and kept the request cap.
    assert result.itinerary.budget.limit == 18000.0 and result.itinerary.budget.within_budget is True


async def test_tool_timeout_is_graceful_and_disclosed(settings, seeded_store, retriever):
    mocks = {
        "get_weather_forecast": {"timeout": True},
        "get_distance_and_travel_time": DISTANCE_MOCK,
    }
    finish = json.dumps({"action": "finish_research"})
    responses = planner_script()[:2] + [json.dumps({"action": "call_tool", "tool": "calculate_trip_budget", "args": {"currency": "INR", "transport": 5600, "stay_per_night": 1900, "nights": 3, "food_per_day": 800, "days": 4, "activities": 700, "buffer_pct": 8}}), finish, json.dumps(sample_draft())]
    result, _ = await _run(settings, seeded_store, retriever, responses, mocks=mocks)
    assert result.status == "ok", result.error
    weather_obs = result.trace.observations[0]
    assert weather_obs.tool == "get_weather_forecast" and weather_obs.ok is False
    assert weather_obs.error == "timed out after 8s"
    assert "Weather unavailable; plan made without it." in result.itinerary.limitations
    assert "Weather unavailable; plan made without it." in result.trace.limitations
    # The planner was told the tool failed and continued with the rest.
    plan_steps = [s for s in result.trace.steps if s.kind == "tool_call"]
    assert plan_steps[0].label == "Weather unavailable (timeout)"
    # limit was auto-filled by the deterministic guardrail (the scripted planner omitted it)
    budget_call = [tc for tc in result.trace.tool_calls if tc.tool == "calculate_trip_budget"][0]
    assert budget_call.args["limit"] == 18000.0


async def test_llm_unavailable_returns_structured_error(settings, seeded_store, retriever):
    result, adapter = await _run(
        settings, seeded_store, retriever, [], fail_with=LLMUnavailableError("Ollama is not reachable at http://localhost:11434"),
    )
    assert result.status == "error"
    assert result.itinerary is None
    assert "Ollama is not reachable" in result.error
    failed = [s for s in result.trace.steps if s.kind == "plan"]
    assert len(failed) == 1 and failed[0].label == "Planner failed: LLM error"
    assert result.trace.steps[-1].kind == "respond" and result.trace.steps[-1].label == "Could not complete the plan"
    assert result.trace.status == "error"


# ================================== budget authority, refs, memory safety
async def test_budget_is_always_the_tool_result_even_if_draft_lies(settings, seeded_store, retriever):
    lying = sample_draft(budget_overrides={"total": 999, "transport": 1, "within_budget": True}, summary="Totally within budget!")
    result, _ = await _run(settings, seeded_store, retriever, planner_script() + [json.dumps(lying)], mocks=STANDARD_MOCKS)
    assert result.status == "ok", result.error
    b = result.itinerary.budget
    assert (b.transport, b.stay, b.food, b.activities, b.buffer, b.total) == (5600.0, 5700.0, 3200.0, 700.0, 1216.0, 16416.0)
    assert b.within_budget is True and b.source_ref == "tool:T3"
    assert any("Budget figures were taken from calculate_trip_budget" in x for x in result.itinerary.limitations)


async def test_unknown_source_refs_are_dropped_and_disclosed(settings, seeded_store, retriever):
    draft = sample_draft(refs=["M1"])
    draft["days"][0]["items"][1]["source_refs"] = ["M1", "M99", "T42", "HallucinatedRef", "memory:not-a-real-id"]
    draft["days"][0]["items"][0]["source_refs"] = ["[T1]", "T2", "tool:T1"]
    draft["memories_used"] = [{"memory_id": "M1", "why": "vibe"}, {"memory_id": "M404", "why": "invented"}]
    result, _ = await _run(settings, seeded_store, retriever, planner_script() + [json.dumps(draft)], mocks=STANDARD_MOCKS)
    assert result.status == "ok", result.error
    it = result.itinerary
    item0_refs = it.days[0].items[0].source_refs
    assert item0_refs == ["tool:T1", "tool:T2"]
    item1_refs = it.days[0].items[1].source_refs
    assert len(item1_refs) == 1 and item1_refs[0].startswith("memory:")
    dumped_without_limits = json.dumps(it.model_dump(exclude={"limitations"}))
    assert "M99" not in dumped_without_limits and "HallucinatedRef" not in dumped_without_limits
    used_ids = [m.memory_id for m in it.memories_used]
    assert result.trace.retrieved_memories[0].memory_id in used_ids
    assert "M404" not in used_ids and "invented" not in json.dumps([m.model_dump() for m in it.memories_used])
    assert any("Ignored unknown source reference(s)" in x for x in it.limitations)
    assert any("M99" in x and "HallucinatedRef" in x for x in it.limitations)


async def test_memory_toggle_and_deletion_change_what_the_agent_sees(settings, seeded_store, retriever):
    draft = json.dumps(sample_draft(refs=["M1"]))
    original_cafe = seeded_store.get_memory("aarav-sp-udaipur-edelweiss")
    assert original_cafe is not None
    first, adapter1 = await _run(settings, seeded_store, retriever, planner_script() + [draft], mocks=STANDARD_MOCKS)
    assert first.status == "ok"
    retrieved_before = {m.memory_id for m in first.trace.retrieved_memories}
    assert "aarav-it-udaipur-2024" in retrieved_before
    planner_prompt_before = adapter1.calls[0]["messages"][1]["content"]
    assert "Four relaxed days in Udaipur" in planner_prompt_before

    try:
        # 1) "Don't use this" toggle -> the memory disappears from retrieval, prompt, draft context and memories_used
        seeded_store.set_active("aarav-it-udaipur-2024", False)
        second, adapter2 = await _run(settings, seeded_store, retriever, planner_script() + [draft], mocks=STANDARD_MOCKS)
        assert second.status == "ok", second.error
        retrieved_after = {m.memory_id for m in second.trace.retrieved_memories}
        assert "aarav-it-udaipur-2024" not in retrieved_after
        assert retrieved_after != retrieved_before
        planner_prompt_after = adapter2.calls[0]["messages"][1]["content"]
        assert "Four relaxed days in Udaipur" not in planner_prompt_after
        assert "aarav-it-udaipur-2024" not in json.dumps(second.itinerary.model_dump())
        assert all(mu.memory_id != "aarav-it-udaipur-2024" for mu in second.itinerary.memories_used)

        # 2) Delete a memory -> also gone from what the agent sees
        assert seeded_store.delete_memory("aarav-sp-udaipur-edelweiss") is True
        third, adapter3 = await _run(settings, seeded_store, retriever, planner_script() + [draft], mocks=STANDARD_MOCKS)
        assert third.status == "ok"
        ids3 = {m.memory_id for m in third.trace.retrieved_memories}
        assert "aarav-sp-udaipur-edelweiss" not in ids3
        assert "Cafe Edelweiss" not in adapter3.calls[0]["messages"][1]["content"]
    finally:
        seeded_store.set_active("aarav-it-udaipur-2024", True)
        seeded_store.upsert_memory(original_cafe)


async def test_pre_retrieval_caps_at_six_memories_including_tool_additions(settings, seeded_store, retriever):
    # Planner asks for more memories via the tool; distinct memories injected must stay <= 6.
    def call(tool: str, args: dict) -> str:
        return json.dumps({"action": "call_tool", "tool": tool, "args": args})

    finish = json.dumps({"action": "finish_research"})
    responses = [
        call("search_personal_memory", {"query": "Udaipur and Goa trips, cafes, packing lists, budget notes", "top_k": 6}),
        call("get_weather_forecast", {"city": "Jaipur", "month": 12}),
        call("get_distance_and_travel_time", {"origin": "Delhi", "destination": "Jaipur"}),
        call("calculate_trip_budget", {"currency": "INR", "transport": 5600, "stay_per_night": 1900, "nights": 3, "food_per_day": 800, "days": 4, "activities": 700, "buffer_pct": 8, "limit": 18000}),
        finish,
        json.dumps(sample_draft()),
    ]
    result, adapter = await _run(settings, seeded_store, retriever, responses, mocks=STANDARD_MOCKS)
    assert result.status == "ok", result.error
    tr = result.trace
    assert tr.planner_steps == 4
    ids = [m.memory_id for m in tr.retrieved_memories]
    assert len(ids) <= 6 and len(ids) == len(set(ids))
    assert [m.ref for m in tr.retrieved_memories] == [f"M{i}" for i in range(1, len(ids) + 1)]
    mem_obs = tr.observations[0]
    assert mem_obs.tool == "search_personal_memory" and mem_obs.ok
    finish_msgs = adapter.calls[4]["messages"]
    obs_t1 = [m["content"] for m in finish_msgs if m["role"] == "user" and "OBSERVATION T1 — search_personal_memory" in m["content"]]
    assert len(obs_t1) == 1
    # memories found by the tool are injected under their M-refs (or explicitly reported as no match)
    assert "Personal memory matches (use these refs)" in obs_t1[0] or "No active memories matched" in obs_t1[0]
    if tr.observations[0].data["count"] > 0:
        assert "Personal memory matches (use these refs):" in obs_t1[0]
        assert f"[M{len(ids)}]" in finish_msgs[1]["content"] or f"[M{len(ids)}]" in obs_t1[0]
    # only one memory-search observation was added; every injected memory has a unique M-ref
    assert len({m.ref for m in tr.retrieved_memories}) == len(tr.retrieved_memories)
