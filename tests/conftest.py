"""Shared pytest fixtures.

The whole test-suite runs offline:
- data (SQLite + Chroma) lives in a throwaway temp directory,
- network tools are exercised through httpx.MockTransport or the toolkit's mocks,
- the LLM is replaced by a scripted adapter (except the ``live`` tests).
"""
from __future__ import annotations

import os
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

# Must be set BEFORE app.config is imported anywhere.
_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix="tastetrip-tests-", dir=os.environ.get("TASTETRIP_TEST_TMP") or None))
os.environ["TASTETRIP_DATA_DIR"] = str(_TEST_DATA_DIR)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

from app.agent.llm import LLMAdapter, LLMResponse  # noqa: E402
from app.config import Settings, get_settings, reset_settings_cache  # noqa: E402
from app.db.session import reset_engines  # noqa: E402
from app.memory.embeddings import get_embedder  # noqa: E402
from app.memory.ingest import seed_database  # noqa: E402
from app.memory.retrieval import MemoryRetriever  # noqa: E402
from app.memory.store import TravelMemoryStore  # noqa: E402

# A fixed "today" so tests are reproducible (winter trip planned in December 2026).
NOW = datetime(2026, 12, 17, 9, 0, 0, tzinfo=timezone.utc)
TODAY = NOW.date()

EXAMPLE_PROMPT = "Plan a 4-day winter trip from Delhi under ₹18,000, similar to my Udaipur trip vibe."


@pytest.fixture(scope="session")
def settings() -> Settings:
    reset_settings_cache()
    reset_engines()
    s = get_settings()
    s.ensure_dirs()
    return s


@pytest.fixture(scope="session")
def embedder(settings: Settings):
    return get_embedder(settings.embedding_model)


@pytest.fixture(scope="session")
def seeded_store(settings: Settings, embedder):
    """The three seed personas (24 memories) in the temp data dir."""
    store = TravelMemoryStore(settings, embedder=embedder)
    seed_database(reset=True, settings=settings, store=store)
    return store


@pytest.fixture(scope="session")
def retriever(seeded_store: TravelMemoryStore, settings: Settings, embedder) -> MemoryRetriever:
    return MemoryRetriever(seeded_store, settings, embedder=embedder)


@pytest.fixture()
def fresh(settings: Settings, embedder, tmp_path: Path):
    """An empty store in its own data dir + unique collection, isolated per test."""
    s = settings.model_copy(
        update={
            "data_dir": tmp_path / "data",
            "chroma_collection": f"test_{uuid.uuid4().hex[:10]}",
        }
    )
    s.ensure_dirs()
    reset_engines()
    store = TravelMemoryStore(s, embedder=embedder)
    ret = MemoryRetriever(store, s, embedder=embedder)
    yield store, ret, s
    reset_engines()


class ScriptedAdapter(LLMAdapter):
    """Offline LLM stand-in: returns queued replies and records every prompt."""

    def __init__(self, responses: list[str], *, model: str = "scripted-test-llm", fail_with: Exception | None = None) -> None:
        self.model = model
        self.spec = model
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.fail_with = fail_with

    async def chat(self, messages, *, json_mode=False, json_schema=None, temperature=None, num_predict=None) -> LLMResponse:
        self.calls.append(
            {"messages": [dict(m) for m in messages], "json_mode": json_mode, "has_schema": json_schema is not None}
        )
        if self.fail_with is not None:
            raise self.fail_with
        if not self._responses:
            raise AssertionError(
                f"ScriptedAdapter ran out of replies after {len(self.calls)} call(s). Last prompt: "
                + (messages[-1]["content"][:300] if messages else "")
            )
        content = self._responses.pop(0)
        return LLMResponse(content=content, model=self.model, latency_ms=5.0, prompt_tokens=10, completion_tokens=20)


def planner_script() -> list[str]:
    """Planner replies for the example prompt: weather, distance, budget, finish."""
    import json

    def call(tool: str, args: dict) -> str:
        return json.dumps({"thought": f"call {tool}", "action": "call_tool", "tool": tool, "args": args})

    return [
        call("get_weather_forecast", {"city": "Jaipur", "month": 12}),
        call("get_distance_and_travel_time", {"origin": "Delhi", "destination": "Jaipur"}),
        call(
            "calculate_trip_budget",
            {
                "currency": "INR", "transport": 5600, "stay_per_night": 1900, "nights": 3,
                "food_per_day": 800, "days": 4, "activities": 700, "buffer_pct": 8, "limit": 18000,
            },
        ),
        json.dumps({"thought": "research complete", "action": "finish_research"}),
    ]


def sample_draft(*, budget_overrides: dict | None = None, refs: list[str] | None = None, **overrides) -> dict:
    """A valid draft itinerary for the Jaipur example (budget copied from the tool output by default)."""
    from app.schemas.tools import BudgetArgs
    from app.tools.budget import compute_budget

    b = compute_budget(
        BudgetArgs(
            currency="INR", transport=5600, stay_per_night=1900, nights=3, food_per_day=800,
            days=4, activities=700, buffer_pct=8, limit=18000,
        )
    )
    bd = dict(b["breakdown"])
    budget = {
        "currency": "INR",
        "transport": bd["transport"], "stay": bd["stay"], "food": bd["food"],
        "activities": bd["activities"], "buffer": bd["buffer"], "total": bd["total"],
        "limit": b["limit"], "within_budget": b["within_budget"], "per_day": b["per_day"],
        "source_ref": "T3",
    }
    if budget_overrides:
        budget.update(budget_overrides)
    refs = refs if refs is not None else ["M1", "T1", "T2"]
    items = [
        {"time": "08:00", "place": "Delhi → Jaipur by AC train", "description": "Morning train, 5h 12m by road equivalent.", "est_cost": 5600, "travel_time": "5h 12m by road; train ~4h 30m", "weather_note": "December averages 8–22°C", "category": "transport", "source_refs": ["T1", "T2"]},
        {"time": "14:00", "place": "Boutique haveli check-in", "description": "3 nights in a quiet haveli.", "est_cost": bd["stay"], "travel_time": "15 min auto", "category": "stay", "source_refs": [refs[0]] if refs else []},
        {"time": "17:00", "place": "Rooftop cafe dinner", "description": "Slow dinner with a city view.", "est_cost": bd["food"], "travel_time": "10 min walk", "category": "food", "source_refs": []},
    ]
    days = []
    for d in range(1, 5):
        day_items = [dict(it) for it in items] if d in (1, 4) else [
            {"time": "09:30", "place": f"Jaipur heritage walk day {d}", "description": "Slow morning walk.", "est_cost": 0, "travel_time": "5 min walk", "category": "activity", "source_refs": ["M2"]},
            {"time": "13:00", "place": "Local thali lunch", "description": "Mild vegetarian thali.", "est_cost": 400, "travel_time": "10 min walk", "category": "food", "source_refs": []},
        ]
        days.append({"day": d, "date": f"2026-12-{20 + d - 1}", "title": f"Day {d} in Jaipur", "items": day_items})
    # Keep the totals coherent with the categories for the verifier (Phase 3): replace the last day with a buffer item.
    days[-1]["items"].append(
        {"time": "20:00", "place": "Trip buffer", "description": "Autos, tips and small splurges.", "est_cost": bd["buffer"], "travel_time": "—", "category": "buffer", "source_refs": ["T3"]}
    )
    draft = {
        "title": "Slow winter Jaipur, 4 days",
        "origin": "Delhi",
        "destination": "Jaipur",
        "start_date": "2026-12-20",
        "end_date": "2026-12-23",
        "summary": "A relaxed four-day winter escape to Jaipur with a lakeside-style boutique stay, slow cafes and crafts.",
        "days": days,
        "budget": budget,
        "memories_used": [{"memory_id": "M1", "why": "Same slow, boutique vibe as the Udaipur trip."}],
        "assumptions": ["Prices are estimates for a boutique stay in December."],
        "open_questions": [],
        "limitations": [],
    }
    draft.update(overrides)
    return draft


WEATHER_MOCK = {
    "ok": True,
    "data": {
        "city": "Jaipur", "country": "India", "mode": "climate_averages", "month": 12, "month_name": "December",
        "averages": {"tmax_c": 22.4, "tmin_c": 8.1, "precip_mm_per_day": 0.3, "rainy_days_pct": 8.0},
        "based_on_years": [2025, 2024],
    },
    "summary": "Checked Open-Meteo: Jaipur December averages (8.1–22.4°C)",
}

DISTANCE_MOCK = {
    "ok": True,
    "data": {
        "origin": "Delhi", "destination": "Jaipur", "same_city": False, "great_circle_km": 242.0,
        "road_distance_km": 281.0, "road_duration_hours": 5.2, "road_duration_text": "5h 12m",
        "road_practical": True, "mode_hint": "road",
    },
    "summary": "Distance Delhi → Jaipur: 281 km (5h 12m by road)",
}

STANDARD_MOCKS = {
    "get_weather_forecast": WEATHER_MOCK,
    "get_distance_and_travel_time": DISTANCE_MOCK,
}
