"""Deterministic verifier pass (Phase 3).

The verifier is intentionally *not* an LLM: it checks the draft itinerary against
the structured profile, the deterministic tool observations and the retrieved
memories, and produces a machine-readable :class:`VerificationResult`.

It has three jobs:

1. **Grounding** - every numeric claim the draft makes (weather, distance,
   budget) must trace back to a successful tool observation.  Personal-memory
   claims must trace back to a retrieved memory.
2. **Hard constraints** - dislikes, dietary restrictions, luggage style, pace
   and the requested trip length are checked against every itinerary item.
3. **Revision feedback** - hard violations (and a requested-length mismatch)
   become short, actionable instructions that the drafting node can feed back
   into one bounded revision attempt.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Iterable, Mapping, Sequence

from app.agent.hints import RequestHints
from app.agent.prompts import PACE_ACTIVITY_CAP
from app.schemas.itinerary import BudgetSummary, DraftItinerary, ItineraryItem
from app.schemas.profile import UserProfile, canonicalize_dislike
from app.schemas.verification import ClaimKind, ConstraintViolation, VerificationClaim, VerificationResult
from app.tools.budget import format_money


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------
_FLIGHT_RE = re.compile(r"\b(flight|fly|airline|air india|indigo|vistara|spicejet|akasa|emirates|qatar airways)\b", re.I)
_TRAIN_RE = re.compile(r"\b(train|rail|shatabdi|rajdhani|vande bharat|irctc|metro)\b", re.I)
_ROAD_RE = re.compile(r"\b(road|drive|driving|cab|taxi|car|bus|jeep|scooter|bike)\b", re.I)
_TIME_RE = re.compile(r"\b(\d{1,2})[:.](\d{2})\s*(am|pm)?\b", re.I)
_HOURS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours)\b", re.I)

_MEAT_WORDS = (
    "chicken", "mutton", "lamb", "beef", "pork", "bacon", "ham", "sausage",
    "fish", "prawn", "shrimp", "crab", "seafood", "meat", "keema", "steak",
)
_DAIRY_WORDS = ("paneer", "cheese", "milk", "curd", "yogurt", "yoghurt", "ghee", "butter", "cream", "lassi", "honey")
_EGG_WORDS = ("egg", "eggs", "omelette", "omelet")
_JAIN_WORDS = ("onion", "garlic", "potato", "aloo", "ginger", "carrot", "beetroot", "radish")
_GLUTEN_WORDS = ("bread", "naan", "pasta", "bakery", "croissant", "pastry", "cake", "pizza", "sandwich", "roti", "paratha")
_NUT_WORDS = ("nut", "nuts", "peanut", "almond", "cashew", "pistachio", "walnut", "hazelnut")
_NIGHTLIFE_WORDS = ("nightclub", "night club", "club", "bar hopping", "bar-hopping", "pub crawl", "party")
_BOAT_WORDS = ("boat ride", "boat-ride", "cruise", "ferry", "boating")
_TRAP_WORDS = ("tourist trap", "tourist-trap", "packaged tour", "group tour", "guided tour", "tout")
_QUEUE_WORDS = ("queue", "long line", "waiting in line", "standing in line")
_CHECKED_BAG_WORDS = ("checked bag", "checked luggage", "check-in bag", "check in bag", "20 kg", "23 kg", "large rucksack", "60l", "60 l", "trekking rucksack")
_SPICY_WORDS = ("extra spicy", "very spicy", "fiery", "vindaloo", "ghost pepper")


def _text(item: ItineraryItem) -> str:
    return " ".join(
        x for x in (item.place, item.description, item.travel_time, item.weather_note or "") if x
    ).lower()


def _has_any(text: str, words: Iterable[str]) -> str | None:
    for word in words:
        if re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", text):
            return word
    return None


def _parse_time(value: str) -> int | None:
    """Return minutes after midnight for 'HH:MM' / '8:05 pm' style strings."""
    if not value:
        return None
    match = _TIME_RE.search(str(value))
    if not match:
        return None
    hour = int(match.group(1))
    minute = int(match.group(2))
    meridiem = (match.group(3) or "").lower()
    if meridiem == "pm" and hour < 12:
        hour += 12
    if meridiem == "am" and hour == 12:
        hour = 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return hour * 60 + minute


def _fmt_time(minutes: int | None) -> str:
    if minutes is None:
        return "unknown time"
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _money(value: float | None, currency: str) -> str:
    if value is None:
        return "—"
    return format_money(value, currency)


def _sum_categories(budget: BudgetSummary) -> float:
    return round(
        float(budget.transport or 0)
        + float(budget.stay or 0)
        + float(budget.food or 0)
        + float(budget.activities or 0)
        + float(budget.buffer or 0),
        2,
    )


def _observation(observations: Sequence[Mapping[str, Any]], tool: str) -> Mapping[str, Any] | None:
    ok = [o for o in observations if o.get("tool") == tool and o.get("ok")]
    return ok[-1] if ok else None


def _resolve_refs(ref: Any, memory_refs: set[str], memory_ids: set[str], tool_ids: set[str]) -> bool:
    text = str(ref or "").strip()
    if not text:
        return False
    match = re.fullmatch(r"[\[\(]?\s*([MT]\s*\d+)\s*[\]\)]?", text, flags=re.I)
    if match:
        text = match.group(1).replace(" ", "").upper()
    if text.startswith("memory:"):
        return text[len("memory:"):] in memory_ids
    if text.startswith("tool:"):
        return text[len("tool:"):].upper() in tool_ids
    return text in memory_refs or text in memory_ids or text in tool_ids


# ---------------------------------------------------------------------------
# claim helpers
# ---------------------------------------------------------------------------
class _Claims:
    def __init__(self) -> None:
        self.items: list[VerificationClaim] = []

    def add(
        self,
        claim: str,
        kind: ClaimKind,
        *,
        verified: bool,
        reason: str,
        source_ref: str | None = None,
        evidence: str | None = None,
        day: int | None = None,
        item_index: int | None = None,
    ) -> VerificationClaim:
        item = VerificationClaim(
            id=f"V{len(self.items) + 1}",
            claim=claim,
            kind=kind,
            source_ref=source_ref,
            verified=verified,
            reason=reason,
            evidence=evidence,
            day=day,
            item_index=item_index,
        )
        self.items.append(item)
        return item


def _weather_claim(claims: _Claims, obs: Mapping[str, Any], draft: DraftItinerary) -> None:
    data = obs.get("data") or {}
    city = data.get("city") or draft.destination
    summary = str(obs.get("summary") or "Weather observation available")
    averages = data.get("averages") or {}
    evidence = None
    if averages:
        evidence = (
            f"{averages.get('tmin_c', '?')}°C min / {averages.get('tmax_c', '?')}°C max"
            + (f", {averages.get('precip_mm_per_day')} mm/day" if averages.get("precip_mm_per_day") is not None else "")
        )
    first = draft.days[0].items[0] if draft.days and draft.days[0].items else None
    claims.add(
        f"{city} weather conditions for the trip",
        "weather",
        verified=True,
        reason=f"Grounded in {obs.get('tool')} observation {obs.get('id')}.",
        source_ref=f"tool:{obs.get('id')}",
        evidence=evidence or summary[:240],
        day=1 if first else None,
        item_index=0 if first else None,
    )


def _distance_claim(claims: _Claims, obs: Mapping[str, Any], draft: DraftItinerary) -> None:
    data = obs.get("data") or {}
    origin = data.get("origin") or draft.origin or "origin"
    destination = data.get("destination") or draft.destination
    distance = data.get("road_distance_km") or data.get("great_circle_km")
    duration = data.get("road_duration_text")
    evidence = f"{distance} km" + (f", {duration}" if duration else "")
    claims.add(
        f"{origin} → {destination} travel distance/time",
        "distance",
        verified=True,
        reason=f"Grounded in {obs.get('tool')} observation {obs.get('id')}.",
        source_ref=f"tool:{obs.get('id')}",
        evidence=evidence,
        day=1,
        item_index=0,
    )


def _budget_claim(
    claims: _Claims,
    obs: Mapping[str, Any] | None,
    draft: DraftItinerary,
    currency: str,
) -> None:
    if obs is None:
        if draft.budget is None:
            return
        claims.add(
            "Trip budget totals",
            "budget",
            verified=False,
            reason="No successful calculate_trip_budget observation exists; totals are estimates.",
            evidence=None,
        )
        return
    data = obs.get("data") or {}
    breakdown = data.get("breakdown") or {}
    total = data.get("total", breakdown.get("total"))
    limit = data.get("limit")
    within = data.get("within_budget")
    parts = [
        f"{key}={breakdown.get(key, 0):g}"
        for key in ("transport", "stay", "food", "activities", "buffer")
    ]
    evidence = " + ".join(parts) + f" = {float(total or 0):g}"
    if limit is not None:
        evidence += f" {'<=' if within else '>'} {float(limit):g}"
    claims.add(
        f"Total trip cost {_money(total, currency)}" + (f" against a {_money(limit, currency)} cap" if limit is not None else ""),
        "budget",
        verified=True,
        reason=f"Grounded in deterministic {obs.get('tool')} observation {obs.get('id')}.",
        source_ref=f"tool:{obs.get('id')}",
        evidence=evidence,
    )


