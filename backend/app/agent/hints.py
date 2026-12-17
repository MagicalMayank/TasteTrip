"""Deterministic hint extraction from the user's request (no LLM).

These hints are given to the planner/draft prompts and used by the precheck that
asks a clarifying question when no duration/date signal exists.
"""
from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel

from app.schemas.profile import UserProfile

WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "a couple of": 2, "couple of": 2,
}

MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9, "october": 10,
    "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_MONTH_RE = r"(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)"

SEASONS: dict[str, int] = {
    "winter": 12, "summer": 5, "monsoon": 8, "rainy": 8, "spring": 3, "autumn": 10, "fall": 10, "post-monsoon": 10,
}

EVENTS = r"(?:diwali|christmas|new year|new year's|holi|eid|onam|pongal|dussehra|navratri|durga puja|independence day|ganesh chaturthi|valentine's?|valentines)"

_TEMPORAL_PHRASES = re.compile(
    rf"\b(next|this|coming|long)\s+(week|weekend|month|year)\b|\bweekend\b|\btomorrow\b|\b{EVENTS}\b",
    re.I,
)

_CUR = r"(?:₹|rs\.?|inr|\$|usd|eur|€|£|gbp)"
_UNIT_NOT_BUDGET = r"(?!\s*(?:kg|kgs|km|kms|k\.m|miles?|hours?|hrs?|h\b|days?|nights?|weeks?|people|persons?|stars?|am|pm|%|percent|°))"

_ORIGIN_STOP = {
    "now", "my", "our", "scratch", "home", "here", "there", "a", "an", "the", "this", "that", "these", "those",
    "home city", "my home", "my hometown", "where i live", "then", "today", "tomorrow", "next", "last",
    "anywhere", "somewhere", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "budget", "under", "cheap", "work", "office", "college", "my place", "my city",
}

_DEST_STOP = _ORIGIN_STOP | set(MONTHS) | set(SEASONS) | {
    "the", "a", "an", "this", "that", "my", "our", "some", "somewhere", "anywhere", "a budget", "a relaxed",
    "total", "all", "advance", "detail", "details", "short", "brief", "january", "february", "march",
}


class RequestHints(BaseModel):
    days: int | None = None
    nights: int | None = None
    budget_limit: float | None = None
    budget_per_day: float | None = None
    currency: str | None = None
    origin: str | None = None
    destination_hint: str | None = None
    similar_to_reference: str | None = None
    month: int | None = None
    season: str | None = None
    has_duration: bool = False
    has_time_signal: bool = False
    explicit_dates: bool = False

    def summary(self) -> str:
        parts: list[str] = []
        if self.days is not None:
            parts.append(f"days={self.days}")
        if self.budget_limit is not None:
            parts.append(f"budget_limit={self.budget_limit:g} {self.currency or ''}".strip())
        if self.budget_per_day is not None:
            parts.append(f"budget_per_day={self.budget_per_day:g}")
        if self.origin:
            parts.append(f"origin={self.origin}")
        if self.month:
            parts.append(f"month={self.month}")
        if self.season:
            parts.append(f"season={self.season}")
        if self.similar_to_reference:
            parts.append(f"similar_to={self.similar_to_reference}")
        if self.destination_hint:
            parts.append(f"destination_hint={self.destination_hint}")
        return ", ".join(parts) if parts else "none"


def detect_currency(text: str) -> str | None:
    if re.search(r"₹|\brs\.?(?=\s*\d|\s|$)|\binr\b|\brupees?\b", text, re.I):
        return "INR"
    if re.search(r"\$|\busd\b|\bdollars?\b", text, re.I):
        return "USD"
    if re.search(r"€|\beur\b|\beuros?\b", text, re.I):
        return "EUR"
    if re.search(r"£|\bgbp\b|\bpounds?\b", text, re.I):
        return "GBP"
    return None


def _amount(num: str, k: str | None) -> float:
    value = float(num.replace(",", ""))
    if k:
        value *= 1000.0
    return value


def extract_budget(text: str) -> tuple[float | None, float | None]:
    """Return (total_budget_limit, budget_per_day)."""
    per_day_total = re.search(
        rf"({_CUR})?\s*([\d,]+(?:\.\d+)?)\s*(k\b)?\s*(?:rupees|rs\.?|inr|usd|dollars?|eur|euros?)?\s*(?:per\s+day|a\s+day|/\s*day|daily|each\s+day|per\s+night|a\s+night)",
        text,
        re.I,
    )
    if per_day_total:
        return None, _amount(per_day_total.group(2), per_day_total.group(3))

    # "under ₹18,000", "budget of $1,500", "₹15k"
    m = re.search(
        rf"(?:under|below|within|less than|up to|upto|max(?:imum)?|budget(?: of| is|:)?|around|about|for|of)?\s*({_CUR})\s*([\d,]+(?:\.\d+)?)\s*(k\b)?{_UNIT_NOT_BUDGET}",
        text,
        re.I,
    )
    if m:
        return _amount(m.group(2), m.group(3)), None

    # "budget 15000", "under 20000 rupees", "limit: 900"
    m = re.search(
        rf"\b(?:budget|limit|cap|under|below|within|max(?:imum)?|less than|up to|upto)\s*(?:of|is|:)?\s*([\d,]+(?:\.\d+)?)\s*(k\b)?\s*(?:rupees|rs\.?|inr|usd|dollars?|eur|euros?)?{_UNIT_NOT_BUDGET}",
        text,
        re.I,
    )
    if m:
        return _amount(m.group(1), m.group(2)), None
    return None, None


def extract_days(text: str) -> int | None:
    m = re.search(r"\b(\d{1,2})\s*[- ]?\s*(?:day|days|night|nights)\b", text, re.I)
    if m:
        value = int(m.group(1))
        return value if 1 <= value <= 60 else None
    m = re.search(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s*[- ]?\s*(?:day|days|night|nights)\b", text, re.I
    )
    if m:
        return WORD_NUMBERS[m.group(1).lower()]
    m = re.search(r"\b(\d{1,2})\s*[- ]?\s*weeks?\b", text, re.I)
    if m:
        value = int(m.group(1)) * 7
        return value if 1 <= value <= 60 else None
    m = re.search(r"\b(one|two|three|four|five|six|seven|eight)\s*[- ]?\s*weeks?\b", text, re.I)
    if m:
        return WORD_NUMBERS[m.group(1).lower()] * 7
    if re.search(r"\b(?:a|one)\s+week\b|\bweekly\b", text, re.I):
        return 7
    if re.search(r"\bfortnight\b|\btwo\s+weeks\b", text, re.I):
        return 14
    if re.search(r"\blong\s+weekend\b", text, re.I):
        return 3
    if re.search(r"\bweekend\b", text, re.I):
        return 2
    return None


def extract_month(text: str) -> tuple[int | None, str | None, bool]:
    """Return (month, season, explicit_date_found)."""
    month = None
    season = None
    explicit_dates = False

    m = re.search(rf"\b(_MONTH_)\s+\d{{1,2}}(?:st|nd|rd|th)?\b".replace("_MONTH_", _MONTH_RE), text, re.I)
    m2 = re.search(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(_MONTH_)\b".replace("_MONTH_", _MONTH_RE), text, re.I)
    chosen = None
    for cand in (m, m2):
        if cand and (chosen is None or cand.start() < chosen.start()):
            chosen = cand
    if chosen:
        month = MONTHS[chosen.group(1).lower()]
        explicit_dates = True
    else:
        m3 = re.search(rf"\b({_MONTH_RE})\b", text, re.I)
        if m3:
            month = MONTHS[m3.group(1).lower()]

    ms = re.search(r"\b(winter|summer|monsoon|rainy|spring|autumn|fall|post-monsoon)\b", text, re.I)
    if ms:
        season = ms.group(1).lower()
        if month is None:
            month = SEASONS[season]
    return month, season, explicit_dates


def _clean_place(raw: str) -> str | None:
    words = raw.strip().split()
    while words and words[-1].lower() in {"under", "on", "in", "for", "with", "and", "to", "from", "budget", "the"}:
        words.pop()
    if not words:
        return None
    place = " ".join(words)
    low = place.lower()
    if low in _ORIGIN_STOP or low in MONTHS or low in SEASONS:
        return None
    return place


def extract_origin(text: str) -> str | None:
    for m in re.finditer(r"\bfrom\s+([A-Za-z][A-Za-z.'-]*(?:\s+[A-Z][A-Za-z.'-]*)?)", text):
        place = _clean_place(m.group(1))
        if place:
            return place
    return None


def extract_destination_hint(text: str) -> str | None:
    for m in re.finditer(r"\b(?:to|in|visit|explore|around)\s+([A-Z][A-Za-z.'-]*(?:\s+[A-Z][A-Za-z.'-]*)?)", text):
        place = _clean_place(m.group(1))
        if place and place.lower() not in _DEST_STOP:
            return place
    return None


def extract_similar_reference(text: str) -> str | None:
    m = re.search(r"\b(?:similar to|like|vibe of|inspired by)\s+(?:my|our|the)\s+([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]*)?)", text)
    if m:
        place = _clean_place(m.group(1))
        if place and place.lower() not in _DEST_STOP:
            return place
    return None


def extract_request_hints(prompt: str, profile: UserProfile, today: date | None = None) -> RequestHints:
    text = (prompt or "").strip()
    currency = detect_currency(text)
    budget_limit, budget_per_day = extract_budget(text)
    days = extract_days(text)
    month, season, explicit_dates = extract_month(text)
    temporal_phrase = bool(_TEMPORAL_PHRASES.search(text))
    origin = extract_origin(text)
    destination_hint = extract_destination_hint(text)
    similar_ref = extract_similar_reference(text)

    has_duration = days is not None
    has_time_signal = bool(has_duration or month is not None or explicit_dates or temporal_phrase)

    # A per-day budget in the request is converted to a total when the trip length is known.
    if budget_per_day is not None and days is not None and budget_limit is None:
        budget_limit = budget_per_day * days

    # Bare "4-day" with only a per-day amount: still keep per-day for the planner.
    return RequestHints(
        days=days,
        nights=max(days - 1, 0) if days is not None else None,
        budget_limit=budget_limit,
        budget_per_day=budget_per_day,
        currency=currency,
        origin=origin,
        destination_hint=destination_hint,
        similar_to_reference=similar_ref,
        month=month,
        season=season,
        has_duration=has_duration,
        has_time_signal=has_time_signal,
        explicit_dates=explicit_dates,
    )


def effective_budget_limit(hints: RequestHints, profile: UserProfile, days: int | None) -> tuple[float | None, str]:
    """Return (limit, source). Explicit request budget wins; otherwise daily_budget × days."""
    if hints.budget_limit is not None:
        return float(hints.budget_limit), "explicit limit in the request"
    if days and days > 0:
        return profile.trip_budget_cap(days), f"profile daily budget {profile.currency} {profile.daily_budget:g} × {days} days"
    return None, "unknown (no day count)"


def precheck_request(prompt: str, profile: UserProfile, hints: RequestHints | None = None) -> str | None:
    """Return ONE clarifying question when essential trip basics are missing, else None."""
    hints = hints or extract_request_hints(prompt, profile)
    if not hints.has_time_signal:
        return "How many days are you planning to travel, and roughly which month or season?"
    if not profile.home_city and not hints.origin:
        return "Which city will you be travelling from?"
    return None
