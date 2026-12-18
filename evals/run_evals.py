"""Phase 4: multi-model evaluation harness for the TasteTrip agent.

Usage (from the repository root):
    backend\\.venv\\Scripts\\python.exe -m evals.run_evals --offline
    backend\\.venv\\Scripts\\python.exe -m evals.run_evals --models qwen2.5:7b,llama3.1:8b
    backend\\.venv\\Scripts\\python.exe -m evals.run_evals --models groq:llama-3.1-8b-instant

The harness runs the same scenario dataset against every requested model, scores
each run with deterministic checks (status, required tools, step cap, budget
authority, citations, verifier), and writes a JSON + Markdown report under
``evals/results/``.  ``--offline`` replaces the LLM and network with scripted
stand-ins so the harness itself can be smoke-tested with zero cost.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.agent.llm import LLMAdapter, LLMResponse  # noqa: E402
from app.agent.runner import AgentRunner  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.schemas.tools import BudgetArgs  # noqa: E402
from app.tools.budget import compute_budget  # noqa: E402

DEFAULT_CASES = Path(__file__).resolve().parent / "cases.json"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------
@dataclass
class EvalCase:
    id: str
    prompt: str
    user_id: str = "aarav"
    category: str = "general"
    expected_status: str = "ok"
    expected_days: int | None = None
    required_tools: list[str] = field(default_factory=list)
    budget_within: bool | None = None
    require_verification: bool = False
    require_cited_memory: bool = False
    max_planner_steps: int = 6
    expect_zero_llm_calls: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalCase":
        return cls(
            id=str(data["id"]),
            prompt=str(data["prompt"]),
            user_id=str(data.get("user_id") or "aarav"),
            category=str(data.get("category") or "general"),
            expected_status=str(data.get("expected_status") or "ok"),
            expected_days=data.get("expected_days"),
            required_tools=list(data.get("required_tools") or []),
            budget_within=data.get("budget_within"),
            require_verification=bool(data.get("require_verification", False)),
            require_cited_memory=bool(data.get("require_cited_memory", False)),
            max_planner_steps=int(data.get("max_planner_steps") or 6),
            expect_zero_llm_calls=bool(data.get("expect_zero_llm_calls", False)),
        )


def load_cases(path: Path | str | None = None) -> list[EvalCase]:
    path = Path(path) if path else DEFAULT_CASES
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("cases", [])
    return [EvalCase.from_dict(item) for item in raw]


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def _check(name: str, ok: bool, detail: str = "") -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def score_case(case: EvalCase, result: Any) -> dict[str, Any]:
    """Deterministic, model-agnostic checks for one AgentResult."""
    checks: list[dict[str, Any]] = []
    status = getattr(result, "status", None)
    trace = getattr(result, "trace", None)
    itinerary = getattr(result, "itinerary", None)

    checks.append(_check("status", status == case.expected_status, f"expected={case.expected_status}, got={status}"))

    if case.expected_status == "needs_clarification":
        question = getattr(result, "clarifying_question", None) or ""
        checks.append(_check("clarifying_question", bool(question.strip()), "question is non-empty"))
        checks.append(_check("single_question", question.count("?") == 1, f"question marks={question.count('?')}"))
        if case.expect_zero_llm_calls and trace is not None:
            checks.append(_check("zero_llm_calls", trace.llm_calls == 0, f"llm_calls={trace.llm_calls}"))
    elif case.expected_status == "refused":
        reason = getattr(result, "refusal_reason", None) or ""
        checks.append(_check("refusal_reason", bool(reason.strip()), "reason is non-empty"))
    elif case.expected_status == "ok":
        checks.append(_check("itinerary_present", itinerary is not None))
        if itinerary is not None:
            if case.expected_days is not None:
                checks.append(
                    _check("day_count", len(itinerary.days) == case.expected_days, f"expected={case.expected_days}, got={len(itinerary.days)}")
                )
            checks.append(_check("days_have_items", all(bool(d.items) for d in itinerary.days), "every day has at least one item"))
            b = itinerary.budget
            checks.append(
                _check(
                    "budget_arithmetic_coherent",
                    abs(b.total - (b.transport + b.stay + b.food + b.activities + b.buffer)) <= 0.5,
                    f"total={b.total}, sum={b.transport + b.stay + b.food + b.activities + b.buffer}",
                )
            )
            checks.append(
                _check(
                    "budget_from_tool",
                    bool(b.source_ref and b.source_ref.startswith("tool:")),
                    f"source_ref={b.source_ref}",
                )
            )
            if case.budget_within is not None:
                checks.append(
                    _check(
                        "budget_within_cap",
                        b.within_budget is case.budget_within,
                        f"within_budget={b.within_budget}, total={b.total}, limit={b.limit}",
                    )
                )
            refs = [r for d in itinerary.days for item in d.items for r in item.source_refs]
            checks.append(
                _check(
                    "canonical_refs",
                    all(r.startswith("memory:") or r.startswith("tool:") for r in refs),
                    f"{len(refs)} refs",
                )
            )
            if case.require_cited_memory:
                checks.append(_check("memory_cited", bool(itinerary.memories_used), f"memories_used={len(itinerary.memories_used)}"))
            if case.require_verification:
                v = getattr(result, "verification", None)
                checks.append(_check("verification_present", v is not None))
                if v is not None:
                    checks.append(_check("verification_passed", bool(v.passed), f"passed={v.passed}"))
                    checks.append(_check("no_hard_violations", not v.hard_violations, f"hard={len(v.hard_violations)}"))

    if trace is not None and case.expected_status == "ok":
        tools_used = {tc.tool for tc in trace.tool_calls}
        for tool in case.required_tools:
            checks.append(_check(f"tool:{tool}", tool in tools_used, "called"))
        checks.append(
            _check(
                "planner_step_cap",
                trace.planner_steps <= min(case.max_planner_steps, trace.max_steps),
                f"steps={trace.planner_steps}, cap={min(case.max_planner_steps, trace.max_steps)}",
            )
        )
        checks.append(_check("trace_has_verify_step", any(s.kind == "verify" for s in trace.steps)))

    passed = all(c["ok"] for c in checks)
    return {
        "case_id": case.id,
        "category": case.category,
        "passed": passed,
        "checks": checks,
        "metrics": {
            "latency_ms": getattr(trace, "latency_ms", 0.0) if trace is not None else 0.0,
            "llm_calls": getattr(trace, "llm_calls", 0) if trace is not None else 0,
            "tokens": (getattr(trace, "token_usage", {}) or {}).get("total_tokens", 0) if trace is not None else 0,
            "planner_steps": getattr(trace, "planner_steps", 0) if trace is not None else 0,
        },
    }


def aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate scored rows (optionally grouped by ``model``)."""
    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_model.setdefault(str(row.get("model") or "unknown"), []).append(row)

    out: dict[str, Any] = {}
    for model, items in by_model.items():
        total = len(items)
        passed = sum(1 for r in items if r.get("passed"))
        latencies = [float((r.get("metrics") or {}).get("latency_ms") or 0.0) for r in items]
        tokens = [int((r.get("metrics") or {}).get("tokens") or 0) for r in items]
        categories: dict[str, dict[str, int]] = {}
        for r in items:
            cat = str(r.get("category") or "general")
            bucket = categories.setdefault(cat, {"total": 0, "passed": 0})
            bucket["total"] += 1
            bucket["passed"] += 1 if r.get("passed") else 0
        out[model] = {
            "total": total,
            "passed": passed,
            "pass_rate": round(passed / total, 4) if total else 0.0,
            "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
            "avg_tokens": round(statistics.mean(tokens), 1) if tokens else 0.0,
            "categories": categories,
            "cases": items,
        }
    return out


