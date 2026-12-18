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


# ---------------------------------------------------------------------------
# constraint checks
# ---------------------------------------------------------------------------
def _check_constraints(
    draft: DraftItinerary,
    *,
    profile: UserProfile,
    hints: RequestHints | None,
    budget_obs: Mapping[str, Any] | None,
    limit_source: str,
    currency: str,
) -> tuple[list[ConstraintViolation], list[VerificationClaim]]:
    violations: list[ConstraintViolation] = []
    satisfied: list[tuple[str, ClaimKind, str, str | None, int | None, int | None]] = []

    def add_violation(rule: str, detail: str, *, hard: bool = True, day: int | None = None, item_index: int | None = None) -> None:
        violations.append(
            ConstraintViolation(rule=rule, detail=detail, severity="violation" if hard else "warning", hard=hard, day=day, item_index=item_index)
        )

    dislikes = {canonicalize_dislike(d) for d in profile.dislikes}
    earliest_transport: tuple[int, int, int] | None = None
    road_legs: list[tuple[float, int, int]] = []
    nightlife_hits: list[tuple[int, int]] = []
    boat_hits: list[tuple[int, int]] = []
    trap_hits: list[tuple[int, int]] = []
    queue_hits: list[tuple[int, int]] = []
    spicy_hits: list[tuple[int, int]] = []
    dietary_hits: list[tuple[str, int, int]] = []
    bag_hits: list[tuple[str, int, int]] = []
    cold_hits: list[tuple[int, int]] = []
    activity_counts: dict[int, int] = {}

    for day in draft.days:
        activity_counts[day.day] = 0
        for idx, item in enumerate(day.items):
            text = _text(item)
            minutes = _parse_time(item.time)
            if item.category == "transport" and minutes is not None:
                if earliest_transport is None or minutes < earliest_transport[0]:
                    earliest_transport = (minutes, day.day, idx)
            if item.category == "transport" and _ROAD_RE.search(text) and not _TRAIN_RE.search(text) and not _FLIGHT_RE.search(text):
                hours = [float(x) for x in _HOURS_RE.findall(text)]
                if hours:
                    road_legs.append((max(hours), day.day, idx))
            if item.category in ("activity", "food", "other"):
                activity_counts[day.day] += 1
            if _has_any(text, _NIGHTLIFE_WORDS):
                nightlife_hits.append((day.day, idx))
            if _has_any(text, _BOAT_WORDS):
                boat_hits.append((day.day, idx))
            if _has_any(text, _TRAP_WORDS):
                trap_hits.append((day.day, idx))
            if _has_any(text, _QUEUE_WORDS):
                queue_hits.append((day.day, idx))
            if _has_any(text, _SPICY_WORDS):
                spicy_hits.append((day.day, idx))
            if _has_any(text, _CHECKED_BAG_WORDS):
                bag_hits.append(("checked luggage", day.day, idx))
            if item.category == "food":
                for restriction in profile.dietary_restrictions:
                    rule = restriction.lower()
                    hit = None
                    if rule == "vegetarian":
                        hit = _has_any(text, _MEAT_WORDS)
                    elif rule == "vegan":
                        hit = _has_any(text, _MEAT_WORDS) or _has_any(text, _DAIRY_WORDS) or _has_any(text, _EGG_WORDS)
                    elif rule == "jain":
                        hit = _has_any(text, _MEAT_WORDS) or _has_any(text, _JAIN_WORDS)
                    elif rule == "halal":
                        hit = _has_any(text, ("pork", "bacon", "ham"))
                    elif rule == "gluten-free":
                        hit = _has_any(text, _GLUTEN_WORDS)
                    elif rule == "lactose-free":
                        hit = _has_any(text, _DAIRY_WORDS)
                    elif rule == "nut-allergy":
                        hit = _has_any(text, _NUT_WORDS)
                    elif rule == "seafood-allergy":
                        hit = _has_any(text, ("fish", "prawn", "shrimp", "crab", "seafood"))
                    if hit:
                        dietary_hits.append((restriction, day.day, idx))
            if "cold-weather" in dislikes:
                weather = (item.weather_note or "").lower()
                if re.search(r"(?:^|[\s(])-\s*\d", weather) or "sub-zero" in weather or "below zero" in weather:
                    cold_hits.append((day.day, idx))

    # ---- early flights / overnight arrivals --------------------------------
    if "early-flights" in dislikes:
        # Check every flight/departure leg (not just the earliest transport item,
        # which might be an acceptable 08:00 train).
        early_flights: list[tuple[int, int, int]] = []
        for day in draft.days:
            for idx, item in enumerate(day.items):
                text = _text(item)
                is_flight = bool(_FLIGHT_RE.search(text)) or "flight" in text
                if item.category != "transport" and not is_flight:
                    continue
                if not (is_flight or "depart" in text):
                    continue
                minutes = _parse_time(item.time)
                if minutes is not None and minutes < 9 * 60:
                    early_flights.append((minutes, day.day, idx))
        bad = min(early_flights) if early_flights else None
        if bad:
            minutes, day_no, idx = bad
            add_violation(
                "early_flights",
                f"Day {day_no} transport leaves at {_fmt_time(minutes)}, before the 09:00 no-early-flights rule.",
                day=day_no,
                item_index=idx,
            )
        else:
            evidence = f"earliest departure {_fmt_time(earliest_transport[0])}" if earliest_transport else "no early departures found"
            satisfied.append(
                ("No flight departs before 09:00 (early-flights dislike respected)", "other", "Matches the traveler's 'Early flights' dislike.", None, earliest_transport[1] if earliest_transport else None, earliest_transport[2] if earliest_transport else None)
            )

    # ---- long road drives ---------------------------------------------------
    if "long-drives" in dislikes:
        long_legs = [x for x in road_legs if x[0] > 3.0]
        if long_legs:
            hours, day_no, idx = max(long_legs)
            add_violation(
                "long_drives",
                f"Day {day_no} has a {hours:g}h road leg, above the 3h long-drives limit.",
                day=day_no,
                item_index=idx,
            )
        else:
            satisfied.append(
                ("No intercity road leg exceeds 3 hours (long-drives dislike respected)", "other", "Matches the traveler's 'Long drives' dislike.", None, None, None)
            )

    # ---- other dislikes -----------------------------------------------------
    if "nightlife" in dislikes:
        if nightlife_hits:
            day_no, idx = nightlife_hits[0]
            add_violation("nightlife", f"Day {day_no} includes a nightlife stop.", day=day_no, item_index=idx)
        else:
            satisfied.append(("No nightlife stops", "other", "Matches the traveler's 'Nightlife' dislike.", None, None, None))
    if "boat-rides" in dislikes:
        if boat_hits:
            day_no, idx = boat_hits[0]
            add_violation("boat_rides", f"Day {day_no} includes a boat ride/ferry.", day=day_no, item_index=idx)
        else:
            satisfied.append(("No boat rides or ferries", "other", "Matches the traveler's 'Boat rides' dislike.", None, None, None))
    if "tourist-traps" in dislikes:
        if trap_hits:
            day_no, idx = trap_hits[0]
            add_violation("tourist_traps", f"Day {day_no} includes a packaged/group tour or tourist trap.", day=day_no, item_index=idx)
        else:
            satisfied.append(("No packaged tours or tourist traps", "other", "Matches the traveler's 'Tourist traps' dislike.", None, None, None))
    if "queues" in dislikes:
        if queue_hits:
            day_no, idx = queue_hits[0]
            add_violation("queues", f"Day {day_no} includes a long queue.", day=day_no, item_index=idx)
        else:
            satisfied.append(("No long-queue attractions", "other", "Matches the traveler's 'Long queues' dislike.", None, None, None))
    if "spicy-food" in dislikes:
        if spicy_hits:
            day_no, idx = spicy_hits[0]
            add_violation("spicy_food", f"Day {day_no} suggests very spicy food.", day=day_no, item_index=idx)
        else:
            satisfied.append(("Food suggestions stay mild", "other", "Matches the traveler's 'Very spicy food' dislike.", None, None, None))
    if "cold-weather" in dislikes:
        if cold_hits:
            day_no, idx = cold_hits[0]
            add_violation("cold_weather", f"Day {day_no} has sub-zero weather.", day=day_no, item_index=idx)
        else:
            satisfied.append(("No sub-zero conditions", "other", "Matches the traveler's 'Bitter cold' dislike.", None, None, None))
    if "crowds" in dislikes:
        # Deterministic proxy: popular sights should be at opening time (<= 10:30).
        crowded = [
            (day.day, idx)
            for day in draft.days
            for idx, item in enumerate(day.items)
            if item.category in ("activity", "other")
            and any(word in _text(item) for word in ("market", "fort", "palace", "temple", "viewpoint", "sunset point"))
            and _parse_time(item.time) is not None
            and _parse_time(item.time) > 10 * 60 + 30
        ]
        if crowded:
            day_no, idx = crowded[0]
            add_violation(
                "crowds",
                f"Day {day_no} visits a popular sight after 10:30; the crowds rule asks for an opening-time slot.",
                hard=False,
                day=day_no,
                item_index=idx,
            )
        else:
            satisfied.append(("Popular sights are timed for quiet/opening windows", "opening_hours", "Matches the traveler's 'Crowds' dislike.", None, None, None))

    # ---- dietary ------------------------------------------------------------
    if profile.dietary_restrictions:
        if dietary_hits:
            restriction, day_no, idx = dietary_hits[0]
            add_violation(
                "dietary",
                f"Day {day_no} food conflicts with the {restriction} restriction.",
                day=day_no,
                item_index=idx,
            )
        else:
            labels = ", ".join(profile.dietary_restrictions)
            satisfied.append((f"All dining stops respect dietary restrictions ({labels})", "other", "Matches the traveler's dietary restrictions.", None, None, None))

    # ---- luggage ------------------------------------------------------------
    luggage_value = getattr(profile.luggage_style, "value", profile.luggage_style)
    if luggage_value == "carry-on":
        if bag_hits:
            _, day_no, idx = bag_hits[0]
            add_violation(
                "luggage",
                f"Day {day_no} suggests checked/large luggage, but the traveler is carry-on only (≤ 7 kg).",
                day=day_no,
                item_index=idx,
            )
        else:
            satisfied.append(("Packing stays within the 7 kg carry-on allowance", "other", "Matches the traveler's carry-on luggage style.", None, None, None))

    # ---- pace ---------------------------------------------------------------
    pace_value = getattr(profile.pace, "value", profile.pace) or "balanced"
    cap = PACE_ACTIVITY_CAP.get(pace_value, 3)
    over = [(day_no, count) for day_no, count in activity_counts.items() if count > cap]
    if over:
        day_no, count = max(over, key=lambda x: x[1])
        add_violation(
            "pace",
            f"Day {day_no} has {count} activity/food items, above the {pace_value} pace cap of {cap}.",
            hard=False,
            day=day_no,
        )
    else:
        satisfied.append((f"Daily activity load fits the {pace_value} pace (≤ {cap} items/day)", "other", "Matches the traveler's pace.", None, None, None))

    # ---- requested trip length ---------------------------------------------
    if hints and hints.days and len(draft.days) != hints.days:
        add_violation(
            "duration",
            f"The request asked for {hints.days} days but the draft has {len(draft.days)}.",
        )

    # ---- budget cap ---------------------------------------------------------
    if budget_obs is not None:
        data = budget_obs.get("data") or {}
        total = data.get("total")
        limit = data.get("limit")
        within = data.get("within_budget")
        if total is not None and limit is not None and within is False:
            if "request" in (limit_source or "").lower():
                add_violation(
                    "budget_cap",
                    f"Total {_money(total, currency)} exceeds the requested cap {_money(limit, currency)}.",
                )
            # Profile-derived caps are disclosed through budget.within_budget, not a hard violation.

    return violations, [
        VerificationClaim(
            id="", claim=text, kind=kind, verified=True, reason=reason, evidence=None,
            day=day, item_index=idx,
        )
        for text, kind, reason, _, day, idx in satisfied
    ]


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def verify_draft(
    draft: DraftItinerary | Mapping[str, Any],
    *,
    observations: Sequence[Mapping[str, Any]] = (),
    retrieved: Sequence[Mapping[str, Any]] = (),
    profile: UserProfile,
    hints: RequestHints | None = None,
    limit: float | None = None,
    currency: str = "INR",
    limit_source: str = "",
    today: date | None = None,
    revision_attempts: int = 0,
) -> VerificationResult:
    """Verify one draft against tools, memories and the traveler's constraints."""
    if not isinstance(draft, DraftItinerary):
        draft = DraftItinerary.model_validate(draft)
    currency = (currency or (draft.budget.currency if draft.budget else None) or profile.currency or "INR").upper()

    memory_refs = {str(m.get("ref")) for m in retrieved if m.get("ref")}
    memory_ids = {str(m.get("memory_id")) for m in retrieved if m.get("memory_id")}
    tool_ids = {str(o.get("id")) for o in observations if o.get("id")}
    claims = _Claims()
    notes: list[str] = []

    weather_obs = _observation(observations, "get_weather_forecast")
    distance_obs = _observation(observations, "get_distance_and_travel_time")
    budget_obs = _observation(observations, "calculate_trip_budget")

    if weather_obs is not None:
        _weather_claim(claims, weather_obs, draft)
    elif any(item.weather_note for day in draft.days for item in day.items):
        claims.add(
            "Weather notes in the itinerary",
            "weather",
            verified=False,
            reason="No successful weather observation exists; weather notes could not be grounded.",
        )

    if distance_obs is not None:
        _distance_claim(claims, distance_obs, draft)
    elif draft.origin and draft.destination and draft.origin.strip().lower() != draft.destination.strip().lower():
        claims.add(
            f"{draft.origin} → {draft.destination} travel time",
            "distance",
            verified=False,
            reason="No successful distance observation exists; travel time could not be grounded.",
        )

    _budget_claim(claims, budget_obs, draft, currency)

    # ---- budget arithmetic --------------------------------------------------
    budget_recomputed: BudgetSummary | None = None
    budget_matches_tool: bool | None = None
    if draft.budget is not None:
        recomputed_total = _sum_categories(draft.budget)
        budget_recomputed = draft.budget.model_copy(
            update={"total": recomputed_total, "currency": draft.budget.currency or currency}
        )
        if abs(recomputed_total - float(draft.budget.total or 0)) > 0.5:
            notes.append(
                f"Draft budget categories sum to {_money(recomputed_total, currency)} but the draft stated "
                f"{_money(draft.budget.total, currency)}."
            )
        if budget_obs is not None:
            data = budget_obs.get("data") or {}
            breakdown = data.get("breakdown") or {}
            diffs = [
                key
                for key in ("transport", "stay", "food", "activities", "buffer", "total")
                if abs(float(getattr(draft.budget, key, 0) or 0) - float(breakdown.get(key, data.get("total", 0) if key == "total" else 0) or 0)) > 0.5
            ]
            budget_matches_tool = not diffs
            if diffs:
                notes.append(
                    "Draft budget differed from the deterministic calculator ("
                    + ", ".join(diffs)
                    + f"); {budget_obs.get('id')} is authoritative."
                )
            else:
                notes.append(f"All budget totals match calculate_trip_budget ({budget_obs.get('id')}).")
    elif budget_obs is not None:
        data = budget_obs.get("data") or {}
        breakdown = data.get("breakdown") or {}
        budget_recomputed = BudgetSummary(
            currency=str(data.get("currency") or currency),
            transport=float(breakdown.get("transport") or 0),
            stay=float(breakdown.get("stay") or 0),
            food=float(breakdown.get("food") or 0),
            activities=float(breakdown.get("activities") or 0),
            buffer=float(breakdown.get("buffer") or 0),
            total=float(data.get("total") or breakdown.get("total") or 0),
            limit=float(data["limit"]) if data.get("limit") is not None else limit,
            within_budget=data.get("within_budget"),
            per_day=float(data["per_day"]) if data.get("per_day") is not None else None,
            source_ref=f"tool:{budget_obs.get('id')}",
        )
        budget_matches_tool = True

    # ---- constraints --------------------------------------------------------
    violations, satisfied_claims = _check_constraints(
        draft,
        profile=profile,
        hints=hints,
        budget_obs=budget_obs,
        limit_source=limit_source,
        currency=currency,
    )
    for claim in satisfied_claims:
        claim.id = f"V{len(claims.items) + 1}"
        claims.items.append(claim)
    for violation in violations:
        if not violation.hard:
            continue
        claims.add(
            violation.detail,
            "other",
            verified=False,
            reason=f"Hard constraint '{violation.rule}' was violated.",
            day=violation.day,
            item_index=violation.item_index,
        )

    # ---- source-ref grounding ----------------------------------------------
    unresolved: list[str] = []
    for day in draft.days:
        for item in day.items:
            for ref in item.source_refs:
                if not _resolve_refs(ref, memory_refs, memory_ids, tool_ids):
                    unresolved.append(str(ref))
    if unresolved:
        notes.append(
            "Unresolved source reference(s) cited by the draft: "
            + ", ".join(sorted(set(unresolved))[:6])
            + ("…" if len(set(unresolved)) > 6 else "")
            + " (they are dropped in the final itinerary)."
        )

    # ---- profile cap disclosure --------------------------------------------
    if budget_obs is not None:
        data = budget_obs.get("data") or {}
        total = data.get("total")
        cap = data.get("limit")
        if total is not None and cap is not None and data.get("within_budget") is False and "request" not in (limit_source or "").lower():
            notes.append(
                f"Total {_money(total, currency)} is above the profile-derived cap {_money(cap, currency)}; "
                "this is disclosed in the budget badge rather than silently changed."
            )
    if limit is not None and budget_obs is None:
        notes.append(f"Requested budget cap {_money(limit, currency)} could not be verified without calculate_trip_budget.")

    unverified = [c for c in claims.items if not c.verified]
    hard = [v for v in violations if v.hard]
    if unverified:
        notes.append(f"{len(unverified)} claim(s) could not be fully verified and are disclosed as limitations.")
    if any(not v.hard for v in violations):
        notes.append(f"{len([v for v in violations if not v.hard])} soft constraint warning(s) recorded.")

    passed = not hard
    return VerificationResult(
        verified=len(claims.items) - len(unverified),
        total=len(claims.items),
        claims=claims.items,
        unverified_claims=unverified,
        constraint_violations=violations,
        revision_attempted=revision_attempts > 0,
        revisions_used=revision_attempts,
        budget_recomputed=budget_recomputed,
        budget_matches_tool=budget_matches_tool,
        notes=notes,
        passed=passed,
    )


# Alias used by callers that prefer an explicit name.
verify_itinerary = verify_draft


def revision_feedback(result: VerificationResult) -> list[str]:
    """Short, actionable instructions for the one bounded revision attempt."""
    feedback: list[str] = []
    for violation in result.hard_violations:
        prefix = {
            "early_flights": "Move every flight departure to 09:00 or later",
            "long_drives": "Replace the long road leg with a train/flight or split it into ≤ 3h hops",
            "duration": "Match the requested trip length exactly",
            "budget_cap": "Reduce costs so the total fits the requested budget cap",
            "dietary": "Replace the conflicting food item with one that respects the dietary restriction",
            "luggage": "Remove checked/large luggage and keep everything within a 7 kg carry-on",
        }.get(violation.rule, violation.detail)
        feedback.append(f"[{violation.rule}] {prefix}. {violation.detail}")
    for claim in result.unverified_claims:
        if claim.kind in ("weather", "distance", "budget"):
            feedback.append(f"Ground the {claim.kind} claim in a tool observation or remove the unsupported numbers.")
    # Keep the feedback compact; the draft prompt already carries the full context.
    seen: list[str] = []
    for item in feedback:
        if item not in seen:
            seen.append(item)
    return seen[:8]


def verification_limitations(result: VerificationResult | None) -> list[str]:
    """Human-readable limitations to merge into the final itinerary."""
    if result is None:
        return []
    out: list[str] = []
    for claim in result.unverified_claims:
        out.append(f"Unverified {claim.kind} claim: {claim.claim} — {claim.reason}")
    for violation in result.constraint_violations:
        if violation.hard:
            out.append(f"Constraint violation ({violation.rule}): {violation.detail}")
    return out
