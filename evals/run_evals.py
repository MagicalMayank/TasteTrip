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


# ---------------------------------------------------------------------------
# offline stand-ins
# ---------------------------------------------------------------------------
_STANDARD_MOCKS = {
    "get_weather_forecast": {
        "ok": True,
        "data": {
            "city": "Jaipur", "country": "India", "mode": "climate_averages", "month": 12, "month_name": "December",
            "averages": {"tmax_c": 22.4, "tmin_c": 8.1, "precip_mm_per_day": 0.3, "rainy_days_pct": 8.0},
            "based_on_years": [2025, 2024],
        },
        "summary": "Checked Open-Meteo: Jaipur December averages (8.1–22.4°C)",
    },
    "get_distance_and_travel_time": {
        "ok": True,
        "data": {
            "origin": "Delhi", "destination": "Jaipur", "same_city": False, "great_circle_km": 242.0,
            "road_distance_km": 281.0, "road_duration_hours": 5.2, "road_duration_text": "5h 12m",
            "road_practical": True, "mode_hint": "road",
        },
        "summary": "Distance Delhi → Jaipur: 281 km (5h 12m by road)",
    },
}


class OfflineAdapter(LLMAdapter):
    """Scripted stand-in used by --offline (no model/network required)."""

    def __init__(self, responses: Sequence[str], model: str = "offline-scripted") -> None:
        self.model = model
        self.spec = model
        self._responses = list(responses)
        self.calls = 0

    async def chat(self, messages, *, json_mode=False, json_schema=None, temperature=None, num_predict=None) -> LLMResponse:
        self.calls += 1
        if not self._responses:
            raise RuntimeError("OfflineAdapter ran out of scripted replies")
        # The draft prompt is identifiable by its revision/hints sections; just pop in order.
        return LLMResponse(content=self._responses.pop(0), model=self.model, latency_ms=1.0, prompt_tokens=10, completion_tokens=20)


def _offline_draft(case: EvalCase) -> dict[str, Any]:
    days_n = int(case.expected_days or 4)
    b = compute_budget(
        BudgetArgs(
            currency="INR", transport=3000, stay_per_night=1500, nights=max(1, days_n - 1),
            food_per_day=600, days=days_n, activities=500, buffer_pct=8, limit=20000,
        )
    )
    bd = b["breakdown"]
    budget = {
        "currency": "INR", "transport": bd["transport"], "stay": bd["stay"], "food": bd["food"],
        "activities": bd["activities"], "buffer": bd["buffer"], "total": bd["total"],
        "limit": b["limit"], "within_budget": b["within_budget"], "per_day": b["per_day"], "source_ref": "T3",
    }
    destination = "Jaipur"
    days = []
    for d in range(1, days_n + 1):
        if d == 1:
            items = [
                {"time": "10:00", "place": f"Delhi → {destination} by AC train", "description": "Relaxed mid-morning train, no early start.", "est_cost": bd["transport"], "travel_time": "4h by train", "category": "transport", "source_refs": ["T2"]},
                {"time": "15:00", "place": "Boutique guesthouse check-in", "description": "Quiet stay for the trip.", "est_cost": bd["stay"], "travel_time": "15 min", "category": "stay", "source_refs": []},
                {"time": "19:00", "place": "Mild vegetarian thali dinner", "description": "Simple local dinner.", "est_cost": bd["food"], "travel_time": "10 min walk", "category": "food", "source_refs": []},
            ]
        elif d == days_n:
            items = [
                {"time": "10:00", "place": f"{destination} → Delhi by AC train", "description": "Return train.", "est_cost": 0, "travel_time": "4h by train", "category": "transport", "source_refs": ["T2"]},
                {"time": "13:00", "place": "Mild vegetarian thali lunch", "description": "Lunch before departure.", "est_cost": 0, "travel_time": "10 min", "category": "food", "source_refs": []},
                {"time": "20:00", "place": "Trip buffer", "description": "Autos, tips and small splurges.", "est_cost": bd["buffer"], "travel_time": "—", "category": "buffer", "source_refs": ["T3"]},
            ]
        else:
            items = [
                {"time": "09:30", "place": f"Heritage walk day {d}", "description": "Quiet morning walk.", "est_cost": 0, "travel_time": "walk", "category": "activity", "source_refs": ["M1"]},
                {"time": "13:00", "place": "Mild vegetarian thali lunch", "description": "Simple lunch.", "est_cost": 400, "travel_time": "10 min walk", "category": "food", "source_refs": []},
            ]
        days.append({"day": d, "date": f"2026-12-{19 + d:02d}", "title": f"Day {d} in {destination}", "items": items})
    return {
        "title": f"Offline eval plan ({days_n} days)",
        "origin": "Delhi",
        "destination": destination,
        "start_date": "2026-12-20",
        "end_date": f"2026-12-{19 + days_n:02d}",
        "summary": "Offline scripted itinerary used to smoke-test the eval harness.",
        "days": days,
        "budget": budget,
        "memories_used": [{"memory_id": "M1", "why": "Vibe match"}],
        "assumptions": ["Offline eval script."],
        "open_questions": [],
        "limitations": [],
    }


def _offline_responses(case: EvalCase) -> list[str]:
    def call(tool: str, args: dict[str, Any]) -> str:
        return json.dumps({"thought": f"call {tool}", "action": "call_tool", "tool": tool, "args": args})

    if case.expected_status == "refused":
        return [json.dumps({"thought": "impossible budget", "action": "refuse", "reason": "This budget cannot cover the trip."})]
    if case.expected_status != "ok":
        return []
    days_n = int(case.expected_days or 4)
    return [
        call("get_weather_forecast", {"city": "Jaipur", "month": 12}),
        call("get_distance_and_travel_time", {"origin": "Delhi", "destination": "Jaipur"}),
        call(
            "calculate_trip_budget",
            {
                "currency": "INR", "transport": 3000, "stay_per_night": 1500, "nights": max(1, days_n - 1),
                "food_per_day": 600, "days": days_n, "activities": 500, "buffer_pct": 8, "limit": 20000,
            },
        ),
        json.dumps({"thought": "research complete", "action": "finish_research"}),
        json.dumps(_offline_draft(case)),
    ]


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------
async def run_case(
    case: EvalCase,
    runner: AgentRunner,
    *,
    today: date,
    now: datetime,
    offline: bool = False,
    model_label: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    result = await runner.run(
        case.prompt,
        case.user_id,
        today=today,
        now=now,
        mocks=_STANDARD_MOCKS if offline else None,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    scored = score_case(case, result)
    scored["model"] = model_label or getattr(runner, "model_name", "unknown")
    scored["elapsed_ms"] = elapsed_ms
    scored["status"] = result.status
    scored["error"] = result.error
    return scored


async def run_cases_with_runner(
    runner: AgentRunner,
    cases: Sequence[EvalCase],
    *,
    model_label: str | None = None,
    offline: bool = False,
    today: date | None = None,
    now: datetime | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    now = now or datetime.now(timezone.utc)
    today = today or now.date()
    rows: list[dict[str, Any]] = []
    for case in cases[:limit] if limit else cases:
        rows.append(await run_case(case, runner, today=today, now=now, offline=offline, model_label=model_label))
    return rows


async def run_suite(
    models: Sequence[str],
    *,
    cases_path: Path | str | None = None,
    settings: Settings | None = None,
    offline: bool = False,
    today: date | None = None,
    now: datetime | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    cases = load_cases(cases_path)
    settings = settings or get_settings()
    rows: list[dict[str, Any]] = []
    for spec in models:
        if offline:
            adapter = OfflineAdapter([])
            # Run cases sequentially, swapping the scripted replies per case.
            runner = AgentRunner(settings, adapter=adapter)
            try:
                if not runner.toolkit.store.list_users():
                    from app.memory.ingest import seed_database

                    seed_database(reset=False, settings=settings, store=runner.toolkit.store)
                for case in cases[:limit] if limit else cases:
                    adapter._responses = _offline_responses(case)
                    adapter.calls = 0
                    row = await run_case(case, runner, today=today or datetime.now(timezone.utc).date(), now=now or datetime.now(timezone.utc), offline=True, model_label=f"offline:{spec}")
                    rows.append(row)
            finally:
                await runner.aclose()
        else:
            runner = AgentRunner(settings, model=spec)
            try:
                rows.extend(
                    await run_cases_with_runner(
                        runner, cases, model_label=spec, offline=False, today=today, now=now, limit=limit,
                    )
                )
            finally:
                await runner.aclose()
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "offline": offline,
        "models": list(models),
        "cases": len(cases),
        "summary": aggregate(rows),
        "rows": rows,
    }
    return report


def write_report(report: dict[str, Any], out_dir: Path | str = DEFAULT_OUT_DIR) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    json_path = out / f"eval-report-{stamp}.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    lines = [
        "# TasteTrip Evaluation Report",
        "",
        f"Generated: {report['generated_at']}  ",
        f"Offline: {report['offline']}  ",
        f"Cases: {report['cases']}",
        "",
        "| Model | Passed | Total | Pass rate | Avg latency (ms) | Avg tokens |",
        "|---|---|---|---|---|---|",
    ]
    for model, s in report["summary"].items():
        lines.append(
            f"| {model} | {s['passed']} | {s['total']} | {s['pass_rate'] * 100:.1f}% | {s['avg_latency_ms']:.0f} | {s['avg_tokens']:.0f} |"
        )
    lines.append("")
    for model, s in report["summary"].items():
        lines.append(f"## {model}")
        lines.append("")
        for case in s["cases"]:
            icon = "PASS" if case["passed"] else "FAIL"
            failed = [c["name"] for c in case["checks"] if not c["ok"]]
            lines.append(f"- **{icon}** `{case['case_id']}`" + (f" — failed: {', '.join(failed)}" if failed else ""))
        lines.append("")
    md_path = out / f"eval-report-{stamp}.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals", description="TasteTrip multi-model evaluation harness")
    parser.add_argument("--models", default=None, help="Comma-separated model specs (default: TASTETRIP_MODEL)")
    parser.add_argument("--cases", default=str(DEFAULT_CASES), help="Path to cases JSON")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Where JSON/Markdown reports are written")
    parser.add_argument("--offline", action="store_true", help="Use scripted LLM + mocked tools (no network/LLM cost)")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N cases")
    parser.add_argument("--today", default=None, help="Override today's date (YYYY-MM-DD)")
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.offline:
        # Offline smoke runs need the seed personas to retrieve memories against.
        from app.memory.store import TravelMemoryStore

        if not TravelMemoryStore(settings).list_users():
            from app.memory.ingest import seed_database

            seed_database(reset=False, settings=settings)
    models = [m.strip() for m in (args.models or settings.model).split(",") if m.strip()]
    today = date.fromisoformat(args.today) if args.today else None
    report = asyncio.run(run_suite(models, cases_path=args.cases, settings=settings, offline=args.offline, today=today, limit=args.limit))
    json_path, md_path = write_report(report, args.out_dir)
    for model, s in report["summary"].items():
        print(f"{model}: {s['passed']}/{s['total']} cases passed ({s['pass_rate'] * 100:.0f}%), avg {s['avg_latency_ms']:.0f} ms")
    print(f"Report: {json_path}")
    print(f"Summary: {md_path}")
    all_passed = all(row["passed"] for row in report["rows"])
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
