"""TasteTrip command line interface.

Usage (from the backend/ directory):
    python -m app.cli plan "Plan a 4-day winter trip from Delhi under ₹18,000, similar to my Udaipur trip vibe." --user aarav
    python -m app.cli plan "..." --show-trace --json --out run.json
    python -m app.cli ask-memory "What do I always pack for cold weather?" --user aarav
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from app.agent.runner import AgentRunner
from app.config import get_settings
from app.memory.retrieval import MemoryRetriever
from app.memory.store import TravelMemoryStore
from app.schemas.itinerary import Itinerary
from app.schemas.memory import MemoryDoc
from app.schemas.trace import AgentResult, TraceStep
from app.tools.base import utcnow
from app.tools.budget import format_money


def _fix_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass


def _hr(char: str = "─", width: int = 78) -> str:
    return char * width


def _print_trace(result: AgentResult, *, show_detail: bool) -> None:
    trace = result.trace
    print(f"\nTRACE  (model {trace.model} · run {trace.run_id} · {trace.latency_ms / 1000:.1f}s · {trace.planner_steps}/{trace.max_steps} tool steps · {trace.llm_calls} LLM calls)")
    print(_hr())
    for step in trace.steps:
        ms = f"{step.latency_ms:.0f} ms" if step.latency_ms else ""
        print(f"  {step.index:>2}. [{step.kind:<9}] {step.label}  {('(' + ms + ')') if ms else ''}")
        if step.detail and (show_detail or step.kind in ("clarify", "refuse", "respond")):
            for line in str(step.detail).splitlines()[:4]:
                print(f"        {line[:160]}")
        if show_detail and step.data:
            if step.kind == "tool_call":
                args = json.dumps(step.data.get("args") or {}, ensure_ascii=False)
                print(f"        args: {args[:200]}")
            elif step.kind == "retrieve":
                for it in step.data.get("items") or []:
                    print(
                        f"        {it.get('ref')} {it.get('doc_type')} | {it.get('title')} | {it.get('date')} | "
                        f"sim={it.get('similarity', 0):.2f} rec={it.get('recency', 0):.2f} score={it.get('score', 0):.2f}"
                    )
                for c in step.data.get("conflicts") or []:
                    print(f"        conflict: {c.get('resolution')}")
            elif step.kind == "plan":
                if step.data.get("tool"):
                    print(f"        tool={step.data.get('tool')} args={json.dumps(step.data.get('args') or {}, ensure_ascii=False)[:200]}")
                if step.data.get("remaining_gaps"):
                    print(f"        gaps after finish: {step.data.get('remaining_gaps')}")
    if trace.observations:
        print(_hr())
        print("OBSERVATIONS")
        for o in trace.observations:
            status = "ok" if o.ok else f"FAILED ({o.error})"
            print(f"  [{o.id}] {o.tool} — {status} — {o.summary or ''} ({o.latency_ms:.0f} ms)")
            if show_detail and o.ok:
                raw = json.dumps(o.data, ensure_ascii=False, default=str)
                print(f"        raw: {raw[:400]}{'…' if len(raw) > 400 else ''}")
            for note in o.limitations:
                print(f"        limitation: {note}")
            if o.injection_flags:
                print(f"        injection flags: {o.injection_flags}")


def _money(value: float | None, currency: str) -> str:
    if value is None:
        return "—"
    return format_money(float(value), currency)


def _print_itinerary(it: Itinerary) -> None:
    print(f"\n{_hr('═')}\n{it.title}\n{_hr('═')}")
    route = f"{it.origin or '?'} → {it.destination}"
    when = ""
    if it.start_date or it.end_date:
        when = f" · {it.start_date or '?'} → {it.end_date or '?'}"
    print(f"{route}{when} · {len(it.days)} days · {it.item_count()} items")
    if it.summary:
        print(f"\n{it.summary}\n")

    for day in it.days:
        date_txt = f" · {day.date}" if day.date else ""
        print(f"DAY {day.day}{date_txt} — {day.title}")
        for item in day.items:
            refs = f"  refs: {', '.join(item.source_refs)}" if item.source_refs else ""
            print(f"  {item.time or '--:--':<7} {item.place}  [{item.category}]  {_money(item.est_cost, it.budget.currency)}")
            if item.description:
                print(f"          {item.description}")
            extras = []
            if item.travel_time:
                extras.append(f"travel: {item.travel_time}")
            if item.weather_note:
                extras.append(f"weather: {item.weather_note}")
            if extras:
                print(f"          {' · '.join(extras)}")
            if refs:
                print(f"         {refs}")
        print()

    b = it.budget
    print("BUDGET")
    parts = [("Transport", b.transport), ("Stay", b.stay), ("Food", b.food), ("Activities", b.activities), ("Buffer", b.buffer)]
    for name, val in parts:
        print(f"  {name:<11} {_money(val, b.currency):>12}")
    print(f"  {'TOTAL':<11} {_money(b.total, b.currency):>12}   (limit {_money(b.limit, b.currency)}"
          + (f", within budget: {'yes' if b.within_budget else 'NO'}" if b.within_budget is not None else "") + ")")
    if b.total and b.limit:
        pct = min(b.total / b.limit, 1.0) if b.limit > 0 else 0.0
        filled = int(round(pct * 32))
        print(f"  [{'█' * filled}{'░' * (32 - filled)}] {pct * 100:.0f}% of cap" + (f" · {_money(b.per_day, b.currency)}/day" if b.per_day else ""))
    if b.source_ref:
        print(f"  source: {b.source_ref} (deterministic calculate_trip_budget)")

    if it.memories_used:
        print("\nMEMORIES USED")
        for m in it.memories_used:
            print(f"  • {m.title or m.memory_id} [{m.doc_type or '?'}] — {m.why}")
    if it.assumptions:
        print("\nASSUMPTIONS")
        for a in it.assumptions:
            print(f"  • {a}")
    if it.open_questions:
        print("\nOPEN QUESTIONS")
        for q in it.open_questions:
            print(f"  ? {q}")
    if it.limitations:
        print("\nLIMITATIONS")
        for x in it.limitations:
            print(f"  ! {x}")


def _print_verification(result: AgentResult) -> None:
    v = result.verification
    if v is None:
        print("\nVERIFIER  not run yet (Phase 3)")
        return
    print(f"\nVERIFIER  {v.badge}  ({v.verified}/{v.total} claims verified)")
    for claim in v.unverified_claims:
        print(f"  flagged: [{claim.kind}] {claim.text} — {claim.reason}")
    for viol in v.constraint_violations:
        print(f"  violation: [{viol.rule}] {viol.detail} ({'hard' if viol.hard else 'soft'})")


def cmd_plan(args: argparse.Namespace) -> int:
    _fix_stdout()
    settings = get_settings()
    if args.model:
        settings = settings.model_copy(update={"model": args.model})
    today: date | None = None
    if args.today:
        today = date.fromisoformat(args.today)

    async def _run() -> AgentResult:
        runner = AgentRunner(settings)
        try:
            return await runner.run(
                args.prompt, args.user, today=today,
                event_sink=None if args.quiet else None,
            )
        finally:
            await runner.aclose()

    t0 = datetime.now(timezone.utc)
    try:
        result = asyncio.run(_run())
    except Exception as exc:
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.out:
        Path(args.out).write_text(result.trace.model_dump_json(indent=2) if not args.json else result.model_dump_json(indent=2), encoding="utf-8")

    if args.json:
        print(result.model_dump_json(indent=2))
        return 0 if result.status == "ok" else 1

    print(_hr("═"))
    print(f"TasteTrip · user={args.user} · model={result.trace.model} · today={result.trace.today}")
    print(f'"{args.prompt}"')
    print(_hr("═"))

    if result.status == "needs_clarification":
        print(f"\nTasteTrip needs one clarification:\n  {result.clarifying_question}")
        _print_trace(result, show_detail=args.show_trace)
        return 1
    if result.status == "refused":
        print(f"\nTasteTrip declined this request:\n  {result.refusal_reason}")
        _print_trace(result, show_detail=args.show_trace)
        return 1
    if result.status == "error" or result.itinerary is None:
        print(f"\nTasteTrip could not complete the plan:\n  {result.error}")
        _print_trace(result, show_detail=args.show_trace)
        return 2

    if args.show_trace:
        _print_trace(result, show_detail=True)
    _print_itinerary(result.itinerary)
    _print_verification(result)
    if not args.show_trace:
        _print_trace(result, show_detail=False)
    return 0


def cmd_ask_memory(args: argparse.Namespace) -> int:
    _fix_stdout()
    settings = get_settings()
    store = TravelMemoryStore(settings)
    retriever = MemoryRetriever(store, settings)
    hits = retriever.retrieve(
        args.user, args.query, doc_type=args.doc_type, top_k=args.k, now=utcnow()
    )
    if args.json:
        print(json.dumps([h.model_dump(mode="json") for h in hits], ensure_ascii=False, indent=2, default=str))
        return 0
    print(f'user={args.user} query="{args.query}" doc_type={args.doc_type or "any"} k={args.k}')
    if not hits:
        print("  (no active memories matched)")
        return 1
    for h in hits:
        print(f"  #{h.rank} [{h.ref}] {h.title} ({h.doc_type}, {str(h.date)[:10]}) sim={h.similarity:.3f} recency={h.recency:.3f} score={h.score:.3f}")
        print(f"      {h.text[:300]}{'…' if len(h.text) > 300 else ''}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tastetrip", description="TasteTrip travel-planning agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="Plan a trip from a natural-language request")
    p.add_argument("prompt")
    p.add_argument("--user", default=None, help="Traveler id (default from settings: aarav)")
    p.add_argument("--model", default=None, help="Model spec, e.g. qwen2.5:7b or groq:llama-3.1-8b-instant")
    p.add_argument("--today", default=None, help="Override today's date (YYYY-MM-DD), useful for reproducible demos")
    p.add_argument("--show-trace", action="store_true", help="Print full trace with retrieval scores, args and observations")
    p.add_argument("--json", action="store_true", help="Print the raw AgentResult JSON instead of the readable report")
    p.add_argument("--out", default=None, help="Write the result/trace JSON to this file")
    p.add_argument("--quiet", action="store_true", help="Accepted for symmetry; live progress is not streamed by the CLI")
    p.set_defaults(func=cmd_plan)

    m = sub.add_parser("ask-memory", help="Query the personal travel memory with retrieval scores")
    m.add_argument("query")
    m.add_argument("--user", default=None)
    m.add_argument("--doc-type", default=None, choices=["past_itinerary", "saved_place", "packing_list", "budget_note", "reflection"])
    m.add_argument("-k", "--k", type=int, default=4)
    m.add_argument("--json", action="store_true")
    m.set_defaults(func=cmd_ask_memory)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "user", None) is None:
        args.user = get_settings().default_user
    if getattr(args, "k", None) is not None:
        args.k = max(1, min(6, int(args.k)))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
