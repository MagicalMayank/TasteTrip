"""Structured itinerary schema returned by the agent (validated with Pydantic)."""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ItemCategory = Literal["transport", "stay", "food", "activity", "buffer", "other"]


def coerce_number(value: Any, default: float | None = None) -> Any:
    """LLMs sometimes emit '1,200', '₹900', '900 INR' - accept those as numbers."""
    if value is None:
        return default
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text == "" or text.lower() in {"free", "none", "n/a", "included", "-", "—"}:
            return 0 if default is None else default
        match = re.search(r"-?\d[\d,]*(?:\.\d+)?", text)
        if match:
            try:
                return float(match.group(0).replace(",", ""))
            except ValueError:
                return default
    return default


def _as_ref_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = re.split(r"[,\s;]+", value.strip())
        return [p.strip() for p in parts if p.strip()]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                ref = item.get("ref") or item.get("id") or item.get("source_ref")
                if ref:
                    out.append(str(ref).strip())
        return out
    return []


class ItineraryItem(BaseModel):
    time: str = Field(default="", max_length=60)
    place: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=1200)
    est_cost: float = Field(default=0, ge=0)
    travel_time: str = Field(default="", max_length=80)
    weather_note: str | None = None
    category: ItemCategory = "activity"
    source_refs: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        d = dict(data)
        for alias in ("cost", "cost_estimate", "estimated_cost", "price"):
            if "est_cost" not in d and alias in d:
                d["est_cost"] = d[alias]
        for alias in ("sources", "source_ref", "refs", "ref", "citations"):
            if not d.get("source_refs") and alias in d:
                d["source_refs"] = d[alias]
        if "weather_note" not in d and "weather" in d:
            d["weather_note"] = d["weather"]
        if "travel_time" not in d:
            for alias in ("travel", "travel_duration", "transit"):
                if alias in d:
                    d["travel_time"] = d[alias]
                    break
        if "category" in d and isinstance(d["category"], str):
            cat = d["category"].strip().lower()
            mapping = {"meals": "food", "sightseeing": "activity", "hotel": "stay", "cafe": "food", "travel": "transport", "misc": "other", "entry": "activity"}
            d["category"] = mapping.get(cat, cat)
            if d["category"] not in {"transport", "stay", "food", "activity", "buffer", "other"}:
                d["category"] = "activity"
        return d

    @field_validator("est_cost", mode="before")
    @classmethod
    def _cost(cls, v: Any) -> Any:
        return coerce_number(v, 0.0)

    @field_validator("source_refs", mode="before")
    @classmethod
    def _refs(cls, v: Any) -> list[str]:
        return _as_ref_list(v)

    @field_validator("time", "description", "travel_time", mode="before")
    @classmethod
    def _none_to_empty(cls, v: Any) -> Any:
        return "" if v is None else v

    @field_validator("weather_note", mode="before")
    @classmethod
    def _weather(cls, v: Any) -> Any:
        if v is None:
            return None
        text = str(v).strip()
        return text or None


class DayPlan(BaseModel):
    day: int = Field(ge=1, le=60)
    date: str | None = None
    title: str = ""
    items: list[ItineraryItem] = Field(min_length=1)

    @field_validator("day", mode="before")
    @classmethod
    def _day(cls, v: Any) -> Any:
        return coerce_number(v, 1)

    @field_validator("date", mode="before")
    @classmethod
    def _date(cls, v: Any) -> Any:
        if v is None:
            return None
        text = str(v).strip()
        return text or None


class BudgetSummary(BaseModel):
    currency: str = "INR"
    transport: float = 0
    stay: float = 0
    food: float = 0
    activities: float = 0
    buffer: float = 0
    total: float = 0
    limit: float | None = None
    within_budget: bool | None = None
    per_day: float | None = None
    source_ref: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        d = dict(data)
        if "currency" in d and isinstance(d["currency"], str):
            d["currency"] = d["currency"].strip().upper()[:3] or "INR"
        return d

    @field_validator("transport", "stay", "food", "activities", "buffer", "total", "limit", "per_day", mode="before")
    @classmethod
    def _nums(cls, v: Any) -> Any:
        return coerce_number(v, None) if v is not None else None

    @field_validator("currency", mode="before")
    @classmethod
    def _cur(cls, v: Any) -> str:
        return str(v or "INR").strip().upper()[:3]


class MemoryUse(BaseModel):
    memory_id: str
    title: str = ""
    doc_type: str | None = None
    why: str = ""
    ref: str | None = None


class DraftItinerary(BaseModel):
    """What the drafting LLM returns (before verification / deterministic budget)."""

    title: str = Field(min_length=2, max_length=200)
    origin: str | None = None
    destination: str = Field(min_length=1, max_length=120)
    start_date: str | None = None
    end_date: str | None = None
    summary: str = ""
    days: list[DayPlan] = Field(min_length=1)
    budget: BudgetSummary | None = None
    memories_used: list[MemoryUse] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        d = dict(data)
        if "budget_summary" in d and "budget" not in d:
            d["budget"] = d["budget_summary"]
        for key in ("assumptions", "open_questions", "limitations", "memories_used"):
            if d.get(key) is None:
                d[key] = []
        if isinstance(d.get("memories_used"), list):
            norm = []
            for m in d["memories_used"]:
                if isinstance(m, str):
                    norm.append({"memory_id": m})
                elif isinstance(m, dict):
                    mm = dict(m)
                    if "memory_id" not in mm:
                        mm["memory_id"] = mm.get("id") or mm.get("ref") or ""
                    if mm.get("memory_id"):
                        norm.append(mm)
            d["memories_used"] = norm
        if isinstance(d.get("assumptions"), str):
            d["assumptions"] = [d["assumptions"]]
        if isinstance(d.get("open_questions"), str):
            d["open_questions"] = [d["open_questions"]]
        if isinstance(d.get("limitations"), str):
            d["limitations"] = [d["limitations"]]
        return d

    @field_validator("origin", "destination", mode="before")
    @classmethod
    def _place(cls, v: Any) -> Any:
        if v is None:
            return None
        return str(v).strip() or None

    @field_validator("start_date", "end_date", "summary", mode="before")
    @classmethod
    def _none_str(cls, v: Any) -> Any:
        if v is None:
            return None
        text = str(v).strip()
        return text or None

    @field_validator("assumptions", "open_questions", "limitations")
    @classmethod
    def _strs(cls, v: list[Any]) -> list[str]:
        return [str(x).strip() for x in v if str(x).strip()]


class Itinerary(DraftItinerary):
    """Final itinerary: draft + resolved references + authoritative budget."""

    user_id: str = "local"
    country_hint: str | None = None
    budget: BudgetSummary = Field(default_factory=BudgetSummary)
    limitations: list[str] = Field(default_factory=list)

    def day_count(self) -> int:
        return len(self.days)

    def item_count(self) -> int:
        return sum(len(d.items) for d in self.days)
