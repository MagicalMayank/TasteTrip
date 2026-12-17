"""Structured traveler profile and hard constraints."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Pace(str, Enum):
    relaxed = "relaxed"
    balanced = "balanced"
    packed = "packed"


class StayStyle(str, Enum):
    hostel = "hostel"
    boutique = "boutique"
    hotel = "hotel"
    homestay = "homestay"


class LuggageStyle(str, Enum):
    carry_on = "carry-on"
    check_in = "check-in"


# Canonical dislike chips shown in onboarding. Unknown values are still accepted
# (slugified) so the chip list can grow without a schema change.
DISLIKE_CATALOG: dict[str, str] = {
    "early-flights": "Early flights",
    "crowds": "Crowds",
    "long-drives": "Long drives",
    "tourist-traps": "Tourist traps",
    "packed-schedules": "Packed schedules",
    "nightlife": "Nightlife",
    "rigid-tours": "Rigid group tours",
    "spicy-food": "Very spicy food",
    "cold-weather": "Bitter cold",
    "boat-rides": "Boat rides",
    "queues": "Long queues",
}

_DISLIKE_ALIASES: dict[str, str] = {
    "early-flight": "early-flights",
    "early-flights": "early-flights",
    "early-flight-departures": "early-flights",
    "crowd": "crowds",
    "crowded-places": "crowds",
    "long-drive": "long-drives",
    "long-road-trips": "long-drives",
    "tourist-trap": "tourist-traps",
    "packed-days": "packed-schedules",
    "packed-schedule": "packed-schedules",
    "packed-days-itinerary": "packed-schedules",
    "packed-itinerary": "packed-schedules",
    "night-life": "nightlife",
    "partying": "nightlife",
    "rigid-tour": "rigid-tours",
    "group-tours": "rigid-tours",
    "spicy": "spicy-food",
    "spicy-food": "spicy-food",
    "bitter-cold": "cold-weather",
    "cold": "cold-weather",
    "boat-ride": "boat-rides",
    "long-queues": "queues",
    "queueing": "queues",
    "waiting-in-line": "queues",
}

DIETARY_CATALOG: dict[str, str] = {
    "vegetarian": "Vegetarian",
    "vegan": "Vegan",
    "jain": "Jain",
    "halal": "Halal",
    "gluten-free": "Gluten-free",
    "lactose-free": "Lactose-free",
    "nut-allergy": "Nut allergy",
    "seafood-allergy": "Seafood allergy",
}

CURRENCY_SYMBOLS: dict[str, str] = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")


def canonicalize_dislike(value: str) -> str:
    slug = slugify(value)
    return _DISLIKE_ALIASES.get(slug, slug)


class UserProfile(BaseModel):
    """Structured profile stored in SQLite (separate from RAG memory)."""

    user_id: str = "local"
    display_name: str = "Traveler"
    home_city: str | None = None
    currency: str = "INR"
    daily_budget: float = Field(default=4000, ge=0, le=1_000_000)
    pace: Pace = Pace.balanced
    stay_style: StayStyle = StayStyle.boutique
    food_preferences: list[str] = Field(default_factory=list)
    dietary_restrictions: list[str] = Field(default_factory=list)
    dislikes: list[str] = Field(default_factory=list)
    luggage_style: LuggageStyle = LuggageStyle.carry_on
    preferred_months: list[int] = Field(default_factory=list)
    onboarded: bool = False
    updated_at: datetime = Field(default_factory=utcnow)

    @field_validator("currency")
    @classmethod
    def _currency(cls, v: str) -> str:
        v = (v or "INR").strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", v):
            raise ValueError("currency must be a 3-letter ISO code, e.g. INR")
        return v

    @field_validator("dislikes", mode="before")
    @classmethod
    def _dislikes(cls, v: Any) -> list[str]:
        if v is None:
            return []
        out: list[str] = []
        for item in v:
            slug = canonicalize_dislike(str(item))
            if slug and slug not in out:
                out.append(slug)
        return out

    @field_validator("dietary_restrictions", mode="before")
    @classmethod
    def _dietary(cls, v: Any) -> list[str]:
        if v is None:
            return []
        out: list[str] = []
        for item in v:
            slug = slugify(str(item))
            if slug and slug not in out:
                out.append(slug)
        return out

    @field_validator("food_preferences", mode="before")
    @classmethod
    def _food_prefs(cls, v: Any) -> list[str]:
        if v is None:
            return []
        return [str(x).strip() for x in v if str(x).strip()]

    @field_validator("preferred_months", mode="before")
    @classmethod
    def _months(cls, v: Any) -> list[int]:
        if v is None:
            return []
        months = sorted({int(m) for m in v})
        for m in months:
            if not 1 <= m <= 12:
                raise ValueError("preferred_months must be 1..12")
        return months

    # ----------------------------------------------------------- constraints
    def trip_budget_cap(self, days: int) -> float:
        """Default hard budget cap for a trip of ``days`` days."""
        return round(float(self.daily_budget) * max(1, int(days)), 2)

    @property
    def baggage_allowance_kg(self) -> int:
        return 7 if self.luggage_style == LuggageStyle.carry_on else 20

    @property
    def baggage_label(self) -> str:
        return "Carry-on only (≤ 7 kg bag)" if self.luggage_style == LuggageStyle.carry_on else "Check-in allowed (≤ 20 kg bag)"

    def has_dislike(self, key: str) -> bool:
        return canonicalize_dislike(key) in self.dislikes

    def compact(self) -> dict[str, Any]:
        """Profile fields relevant to planning (no user_id / timestamps)."""
        data = self.model_dump(mode="json", exclude={"user_id", "updated_at", "onboarded"})
        data["dislikes"] = [DISLIKE_CATALOG.get(d, d.replace("-", " ")) for d in self.dislikes]
        data["dietary_restrictions"] = [DIETARY_CATALOG.get(d, d.replace("-", " ")) for d in self.dietary_restrictions]
        data["baggage_allowance_kg"] = self.baggage_allowance_kg
        return data

    def constraint_lines(self) -> list[str]:
        """Human/LLM readable hard constraints."""
        lines = [
            f"Daily budget: {CURRENCY_SYMBOLS.get(self.currency, self.currency + ' ')}{self.daily_budget:,.0f}/day (currency {self.currency}).",
            f"Pace: {self.pace.value}. Stay style: {self.stay_style.value}.",
            f"Luggage: {self.baggage_label}.",
        ]
        if self.home_city:
            lines.append(f"Home city: {self.home_city}.")
        if self.dislikes:
            lines.append("Dislikes (must be avoided): " + ", ".join(DISLIKE_CATALOG.get(d, d.replace('-', ' ')) for d in self.dislikes) + ".")
        if self.dietary_restrictions:
            lines.append("Dietary restrictions (must be respected in every food suggestion): " + ", ".join(DIETARY_CATALOG.get(d, d.replace('-', ' ')) for d in self.dietary_restrictions) + ".")
        if self.food_preferences:
            lines.append("Food preferences: " + ", ".join(self.food_preferences) + ".")
        if self.preferred_months:
            lines.append("Preferred travel months: " + ", ".join(str(m) for m in self.preferred_months) + ".")
        return lines


def make_blank_profile(user_id: str = "local") -> UserProfile:
    return UserProfile(user_id=user_id, display_name="Traveler", onboarded=False)
