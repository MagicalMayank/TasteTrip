"""Travel-memory document schemas (RAG layer)."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class MemoryType(str, Enum):
    past_itinerary = "past_itinerary"
    saved_place = "saved_place"
    packing_list = "packing_list"
    budget_note = "budget_note"
    reflection = "reflection"


PLACE_CATEGORIES = {"cafe", "stay", "viewpoint", "food", "activity"}
BUDGET_TIERS = {"budget", "mid", "premium"}
SENTIMENTS = {"positive", "mixed", "negative"}
PACES = {"relaxed", "balanced", "packed"}


def _to_utc(value: Any) -> datetime:
    """Normalise dates/datetimes to timezone-aware UTC datetimes."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            dt = datetime.strptime(text[:10], "%Y-%m-%d")
    else:
        raise ValueError("date must be an ISO date/datetime string")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [p.strip() for p in value.split(",") if p.strip()]
    return [str(v).strip() for v in value if str(v).strip()]


def validate_memory_metadata(doc_type: MemoryType, metadata: dict[str, Any], date: datetime) -> dict[str, Any]:
    """Validate + normalise per-type metadata required by the RAG design."""
    meta = dict(metadata or {})
    meta.setdefault("date", date.date().isoformat())

    def need_str(key: str) -> str:
        val = meta.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{doc_type.value}: metadata.{key} is required and must be a non-empty string")
        meta[key] = val.strip()
        return meta[key]

    if doc_type == MemoryType.past_itinerary:
        need_str("destination")
        need_str("season")
        tier = need_str("budget_tier").lower()
        if tier not in BUDGET_TIERS:
            raise ValueError(f"past_itinerary: budget_tier must be one of {sorted(BUDGET_TIERS)}")
        meta["budget_tier"] = tier
        pace = need_str("pace").lower()
        if pace not in PACES:
            raise ValueError(f"past_itinerary: pace must be one of {sorted(PACES)}")
        meta["pace"] = pace
        rating = meta.get("rating")
        if not isinstance(rating, (int, float)) or isinstance(rating, bool) or not 1 <= float(rating) <= 5:
            raise ValueError("past_itinerary: rating must be a number between 1 and 5")
        meta["rating"] = int(rating) if float(rating).is_integer() else float(rating)
        if "vibe_tags" in meta:
            meta["vibe_tags"] = _as_str_list(meta["vibe_tags"])
    elif doc_type == MemoryType.saved_place:
        need_str("city")
        category = need_str("category").lower()
        if category not in PLACE_CATEGORIES:
            raise ValueError(f"saved_place: category must be one of {sorted(PLACE_CATEGORIES)}")
        meta["category"] = category
        meta["vibe_tags"] = _as_str_list(meta.get("vibe_tags"))
    elif doc_type == MemoryType.packing_list:
        need_str("trip_type")
        need_str("season")
        duration = meta.get("duration_days")
        if not isinstance(duration, (int, float)) or isinstance(duration, bool) or duration <= 0:
            raise ValueError("packing_list: duration_days must be a positive number")
        meta["duration_days"] = int(duration)
    elif doc_type == MemoryType.budget_note:
        need_str("destination")
        need_str("currency")
        meta["currency"] = meta["currency"].upper()
        daily = meta.get("daily_avg")
        if not isinstance(daily, (int, float)) or isinstance(daily, bool) or daily < 0:
            raise ValueError("budget_note: daily_avg must be a non-negative number")
        meta["splurge_items"] = _as_str_list(meta.get("splurge_items"))
    elif doc_type == MemoryType.reflection:
        need_str("destination")
        sentiment = need_str("sentiment").lower()
        if sentiment not in SENTIMENTS:
            raise ValueError(f"reflection: sentiment must be one of {sorted(SENTIMENTS)}")
        meta["sentiment"] = sentiment
    return meta


class MemoryDay(BaseModel):
    day: int = Field(ge=1)
    title: str = ""
    text: str


class MemoryDoc(BaseModel):
    """A single memory as stored in SQLite and mirrored (chunked) in Chroma."""

    memory_id: str = Field(min_length=3, max_length=80)
    user_id: str = Field(min_length=1, max_length=80)
    doc_type: MemoryType
    title: str = Field(default="", max_length=200)
    text: str = ""
    date: datetime
    source: str = "manual"
    metadata: dict[str, Any] = Field(default_factory=dict)
    days: list[MemoryDay] = Field(default_factory=list)
    groups: dict[str, list[str]] = Field(default_factory=dict)
    active: bool = True

    @field_validator("memory_id")
    @classmethod
    def _id(cls, v: str) -> str:
        v = v.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_\-]{2,79}", v):
            raise ValueError("memory_id may only contain letters, digits, '-' and '_'")
        return v

    @field_validator("date", mode="before")
    @classmethod
    def _date(cls, v: Any) -> datetime:
        return _to_utc(v)

    @field_validator("groups", mode="before")
    @classmethod
    def _groups(cls, v: Any) -> dict[str, list[str]]:
        if not v:
            return {}
        out: dict[str, list[str]] = {}
        for key, items in dict(v).items():
            out[str(key)] = [str(i).strip() for i in items if str(i).strip()]
        return out

    @model_validator(mode="after")
    def _meta(self) -> "MemoryDoc":
        self.metadata = validate_memory_metadata(self.doc_type, self.metadata, self.date)
        if self.days:
            self.days = sorted(self.days, key=lambda d: d.day)
        return self

    @property
    def date_ts(self) -> float:
        return self.date.timestamp()

    def to_public(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class MemoryCreate(BaseModel):
    """Payload for creating a memory (API / post-trip reflection form)."""

    doc_type: MemoryType
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(default="", max_length=8000)
    date: datetime | None = None
    source: str = "manual"
    metadata: dict[str, Any] = Field(default_factory=dict)
    days: list[MemoryDay] = Field(default_factory=list)
    groups: dict[str, list[str]] = Field(default_factory=dict)

    @field_validator("date", mode="before")
    @classmethod
    def _date(cls, v: Any) -> Any:
        return _to_utc(v) if v is not None else None


class MemoryUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    text: str | None = Field(default=None, max_length=8000)
    date: datetime | None = None
    metadata: dict[str, Any] | None = None
    days: list[MemoryDay] | None = None
    groups: dict[str, list[str]] | None = None
    active: bool | None = None

    @field_validator("date", mode="before")
    @classmethod
    def _date(cls, v: Any) -> Any:
        return _to_utc(v) if v is not None else None


class RetrievedMemory(BaseModel):
    """One retrieved chunk with its similarity, recency and final score."""

    ref: str | None = None
    memory_id: str
    chunk_id: str
    user_id: str
    doc_type: MemoryType
    title: str
    text: str
    date: datetime
    source: str = "manual"
    metadata: dict[str, Any] = Field(default_factory=dict)
    similarity: float
    recency: float
    score: float
    rank: int = 0
    superseded_by: str | None = None


class MemoryConflict(BaseModel):
    topic: str
    older_memory_id: str
    older_date: datetime
    older_stance: str
    newer_memory_id: str
    newer_date: datetime
    newer_stance: str
    resolution: str
    used_memory_id: str
