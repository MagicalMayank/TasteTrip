"""Verifier output schemas."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.itinerary import BudgetSummary

ClaimKind = Literal["cost", "budget", "distance", "duration", "weather", "price", "opening_hours", "other"]


class VerificationClaim(BaseModel):
    id: str = ""
    claim: str
    kind: ClaimKind = "other"
    source_ref: str | None = None
    verified: bool = False
    reason: str = ""
    evidence: str | None = None
    day: int | None = None
    item_index: int | None = None


class ConstraintViolation(BaseModel):
    rule: str  # budget_cap | early_flights | long_drives | crowds | dietary | luggage | pace | ...
    detail: str
    severity: Literal["violation", "warning"] = "violation"
    hard: bool = True
    day: int | None = None
    item_index: int | None = None


class VerificationResult(BaseModel):
    verified: int = 0
    total: int = 0
    claims: list[VerificationClaim] = Field(default_factory=list)
    unverified_claims: list[VerificationClaim] = Field(default_factory=list)
    constraint_violations: list[ConstraintViolation] = Field(default_factory=list)
    revision_attempted: bool = False
    revisions_used: int = 0
    budget_recomputed: BudgetSummary | None = None
    budget_matches_tool: bool | None = None
    notes: list[str] = Field(default_factory=list)
    passed: bool = True

    @property
    def badge(self) -> str:
        return f"Verified: {self.verified}/{self.total} claims"

    @property
    def hard_violations(self) -> list[ConstraintViolation]:
        return [v for v in self.constraint_violations if v.hard]


class VerifierChecklist(BaseModel):
    """Compact view used by the UI 'click to see' panel."""

    checks: list[dict[str, Any]] = Field(default_factory=list)
