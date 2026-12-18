"""LangGraph trip-planning agent: precheck -> retrieve -> plan -> (tool_call -> observe)* -> draft -> verify -> respond."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Callable

from langgraph.graph import END, StateGraph

from app.agent.hints import RequestHints, precheck_request
from app.agent.llm import LLMAdapter, LLMError, LLMResponse
from app.agent.parsing import PlannerDecision, parse_draft_json, parse_planner_decision
from app.agent.prompts import (
    DRAFT_JSON_SCHEMA,
    draft_system_prompt,
    draft_user_prompt,
    memory_block,
    observation_message,
    planner_system_prompt,
    planner_user_prompt,
    repair_message,
)
from app.agent.state import AgentState
from app.agent.verifier import revision_feedback, verification_limitations, verify_draft
from app.config import Settings
from app.schemas.itinerary import BudgetSummary, DraftItinerary, Itinerary, MemoryUse
from app.schemas.memory import MemoryConflict, RetrievedMemory
from app.schemas.profile import UserProfile
from app.schemas.tools import Observation, ToolCallRecord
from app.schemas.trace import TraceStep
from app.tools.base import utcnow
from app.tools.budget import format_money
from app.tools.registry import AgentToolkit, observation_from_outcome


def _parse_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value or "").replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        dt = utcnow()
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        item = (item or "").strip()
        if item and item not in out:
            out.append(item)
    return out


@dataclass
class RunContext:
    settings: Settings
    adapter: LLMAdapter
    toolkit: AgentToolkit
    prompt: str
    user_id: str
    profile: UserProfile
    hints: RequestHints
    today: date
    now: datetime
    mocks: dict[str, Any] = field(default_factory=dict)
    sink: Callable[[dict[str, Any]], None] | None = None
    limit: float | None = None
    limit_source: str = ""
    currency: str = "INR"
    run_id: str = ""
    t_start: float = field(default_factory=time.perf_counter)


class TripGraph:
    """Builds and runs the LangGraph state machine for one request."""

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx

    # ------------------------------------------------------------ utilities
    def _emit(self, event: dict[str, Any]) -> None:
        if self.ctx.sink is not None:
            try:
                self.ctx.sink(event)
            except Exception:  # a broken SSE sink must never break a run
                pass

    def _step(
        self,
        state: AgentState,
        kind: str,
        label: str,
        *,
        detail: str = "",
        started: datetime | None = None,
        latency_ms: float = 0.0,
        data: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        steps = list(state.get("trace_steps") or [])
        step = TraceStep(
            index=len(steps) + 1,
            kind=kind,  # type: ignore[arg-type]
            label=label,
            detail=detail,
            started_at=started or utcnow(),
            latency_ms=round(float(latency_ms), 1),
            data=data or {},
        ).model_dump(mode="json")
        steps.append(step)
        self._emit({"type": "step", "run_id": self.ctx.run_id, "step": step})
        return steps

    async def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        phase: str,
        usage: dict[str, Any],
        breakdown: dict[str, float],
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        num_predict: int | None = None,
    ) -> tuple[LLMResponse, dict[str, Any], dict[str, float]]:
        t0 = time.perf_counter()
        resp = await self.ctx.adapter.chat(
            messages,
            json_mode=json_mode,
            json_schema=json_schema,
            temperature=temperature,
            num_predict=num_predict,
        )
        latency = (time.perf_counter() - t0) * 1000.0
        usage = dict(usage)
        usage["llm_calls"] = int(usage.get("llm_calls", 0)) + 1
        usage["prompt_tokens"] = int(usage.get("prompt_tokens", 0)) + int(resp.prompt_tokens)
        usage["completion_tokens"] = int(usage.get("completion_tokens", 0)) + int(resp.completion_tokens)
        usage["llm_ms"] = round(float(usage.get("llm_ms", 0.0)) + latency, 1)
        breakdown = dict(breakdown)
        breakdown[phase] = round(float(breakdown.get(phase, 0.0)) + latency, 1)
        return resp, usage, breakdown

    def _memory_query(self) -> str:
        parts = [self.ctx.prompt.strip()]
        ref = self.ctx.hints.similar_to_reference
        if ref and ref.lower() not in self.ctx.prompt.lower().split("similar to")[-1]:
            parts.append(f"{ref} trip")
        if self.ctx.profile.food_preferences:
            parts.append(" ".join(self.ctx.profile.food_preferences))
        return " ".join(p for p in parts if p)

    def _budget_cap_text(self) -> str:
        if self.ctx.limit is not None:
            return f"{self.ctx.currency} {self.ctx.limit:,.0f} ({self.ctx.limit_source})"
        return f"unknown - estimate a sensible cap in {self.ctx.currency} from the traveler's profile and state it in assumptions"

    def _is_same_city(self) -> bool:
        origin = (self.ctx.hints.origin or self.ctx.profile.home_city or "").strip().lower()
        dest = (self.ctx.hints.destination_hint or "").strip().lower()
        return bool(origin and dest and origin == dest)

    def _expected_days(self) -> int | None:
        if self.ctx.hints.days:
            return self.ctx.hints.days
        # e.g. "weekend" already maps to 2 days; otherwise let the draft decide.
        return None

    def _research_gaps(self, state: AgentState) -> list[str]:
        observations = state.get("observations") or []
        attempted = {o.get("tool") for o in observations}
        gaps: list[str] = []
        if "get_weather_forecast" not in attempted:
            gaps.append("get_weather_forecast for the destination (start_date if within 14 days, otherwise month)")
        if not self._is_same_city() and "get_distance_and_travel_time" not in attempted:
            gaps.append("get_distance_and_travel_time from the origin to the destination")
        if "calculate_trip_budget" not in attempted:
            gaps.append("calculate_trip_budget (pass the budget cap as limit)")
        else:
            ok_budgets = [o for o in observations if o.get("tool") == "calculate_trip_budget" and o.get("ok")]
            if ok_budgets:
                data = ok_budgets[-1].get("data") or {}
                if data.get("within_budget") is False:
                    gaps.append(
                        "calculate_trip_budget again with cheaper inputs so the total fits within the limit "
                        "(or choose refuse if the trip is impossible within budget)"
                    )
        return gaps

    def _budget_observation(self, observations: list[dict[str, Any]]) -> dict[str, Any] | None:
        ok = [o for o in observations if o.get("tool") == "calculate_trip_budget" and o.get("ok")]
        return ok[-1] if ok else None

    # -------------------------------------------------------------- precheck
    async def precheck(self, state: AgentState) -> dict[str, Any]:
        started = utcnow()
        hints = self.ctx.hints
        q = precheck_request(self.ctx.prompt, self.ctx.profile, hints)
        detail = f"hints: {hints.summary()}; budget cap: {self._budget_cap_text()}"
        if q:
            steps = self._step(
                state, "clarify", f"Clarifying question: {q}", detail=detail, started=started,
                data={"missing": "duration_or_origin"},
            )
            return {"status": "needs_clarification", "clarifying_question": q, "next_route": "respond", "trace_steps": steps}
        steps = self._step(state, "precheck", "Request check: duration and origin signals found", detail=detail, started=started)
        return {"status": "running", "trace_steps": steps}

    def route_after_precheck(self, state: AgentState) -> str:
        return "retrieve" if state.get("status") == "running" else "respond"

    # -------------------------------------------------------------- retrieve
    async def retrieve(self, state: AgentState) -> dict[str, Any]:
        started = utcnow()
        t0 = time.perf_counter()
        settings = self.ctx.settings
        limitations = list(state.get("limitations") or [])
        query = self._memory_query()
        hits: list[RetrievedMemory] = []
        conflicts: list[MemoryConflict] = []
        try:
            raw_hits = self.ctx.toolkit.retriever.retrieve(
                self.ctx.user_id, query, top_k=settings.max_memories, now=self.ctx.now
            )
            from app.memory.safety import resolve_memory_conflicts  # local import avoids a cycle

            resolved, conflicts = resolve_memory_conflicts(
                raw_hits, profile=self.ctx.profile, now=self.ctx.now, max_items=settings.initial_memories
            )
            hits = resolved
        except Exception as exc:  # retrieval must never crash a run
            note = "Memory retrieval unavailable; plan made without personal memories."
            if note not in limitations:
                limitations.append(note)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            steps = self._step(state, "retrieve", "Memory retrieval unavailable", detail=f"{type(exc).__name__}: {exc}", started=started, latency_ms=latency_ms)
            return {"retrieved": [], "conflicts": [], "limitations": limitations, "trace_steps": steps, "status": "running"}

        retrieved: list[dict[str, Any]] = []
        for i, hit in enumerate(hits, start=1):
            dump = hit.model_dump(mode="json")
            dump["ref"] = f"M{i}"
            retrieved.append(dump)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        titles = _dedupe([m["title"] for m in retrieved])
        label = f"Retrieved {len(retrieved)} memories"
        detail = "; ".join(f"{m['ref']} {m['doc_type']} — {m['title']} ({str(m['date'])[:10]})" for m in retrieved)
        if conflicts:
            detail += " | conflicts resolved: " + "; ".join(c.resolution for c in conflicts)
        steps = self._step(
            state, "retrieve", label, detail=detail, started=started, latency_ms=latency_ms,
            data={
                "query": query,
                "count": len(retrieved),
                "distinct_memories": len(titles),
                "items": [
                    {"ref": m["ref"], "memory_id": m["memory_id"], "doc_type": m["doc_type"], "title": m["title"], "date": str(m["date"])[:10], "score": m["score"], "similarity": m["similarity"], "recency": m["recency"]}
                    for m in retrieved
                ],
                "conflicts": [c.model_dump(mode="json") for c in conflicts],
            },
        )
        messages = [
            {"role": "system", "content": planner_system_prompt(self.ctx.toolkit.tool_specs(), self.ctx.today, settings.max_steps)},
            {
                "role": "user",
                "content": planner_user_prompt(
                    profile=self.ctx.profile,
                    prompt=self.ctx.prompt,
                    hints=self.ctx.hints,
                    memories=retrieved,
                    budget_cap_text=self._budget_cap_text(),
                    currency=self.ctx.currency,
                    today=self.ctx.today,
                ),
            },
        ]
        return {
            "retrieved": retrieved,
            "conflicts": [c.model_dump(mode="json") for c in conflicts],
            "planner_messages": messages,
            "limitations": limitations,
            "trace_steps": steps,
            "status": "running",
        }

    # ------------------------------------------------------------------ plan
    async def plan(self, state: AgentState) -> dict[str, Any]:
        started = utcnow()
        t0 = time.perf_counter()
        settings = self.ctx.settings
        messages = list(state.get("planner_messages") or [])
        step_count = int(state.get("step_count") or 0)
        max_steps = int(settings.max_steps)
        usage = dict(state.get("usage") or {})
        breakdown = dict(state.get("latency_breakdown") or {})
        decisions = list(state.get("planner_decisions") or [])
        known_tools = set(self.ctx.toolkit.tool_names())

        decision: PlannerDecision | None = None
        raw_text = ""
        json_fixes = 0
        tool_fixes = 0
        gap_nudges = 0

        while True:
            try:
                resp, usage, breakdown = await self._chat(
                    messages, phase="planner", usage=usage, breakdown=breakdown,
                    json_mode=True, temperature=settings.llm_temperature, num_predict=settings.llm_num_predict_planner,
                )
            except LLMError as exc:
                total_ms = (time.perf_counter() - t0) * 1000.0
                steps = self._step(state, "plan", "Planner failed: LLM error", detail=str(exc), started=started, latency_ms=total_ms, data={"error": str(exc)})
                return {
                    "status": "error", "error": str(exc), "next_route": "respond", "planner_messages": messages,
                    "usage": usage, "latency_breakdown": breakdown, "trace_steps": steps, "step_count": step_count,
                }
            raw_text = resp.content or ""
            decision = parse_planner_decision(raw_text)

            if decision is None:
                if json_fixes < 1:
                    json_fixes += 1
                    messages = messages + [
                        {"role": "assistant", "content": raw_text[:400] or "(empty reply)"},
                        {
                            "role": "user",
                            "content": (
                                "Your reply was not a valid decision JSON object. Reply with ONLY one JSON object like "
                                "{\"thought\": \"...\", \"action\": \"call_tool\", \"tool\": \"...\", \"args\": {...}} "
                                "or {\"thought\": \"...\", \"action\": \"finish_research\"}."
                            ),
                        },
                    ]
                    continue
                decision = PlannerDecision(thought="(planner output was not valid JSON; moving on)", action="finish_research")

            if decision.action == "call_tool" and decision.tool not in known_tools:
                if tool_fixes < 1:
                    tool_fixes += 1
                    messages = messages + [
                        {"role": "assistant", "content": raw_text[:400]},
                        {
                            "role": "user",
                            "content": f"Unknown tool '{decision.tool}'. Available tools: {', '.join(sorted(known_tools))}. Choose a valid tool and valid args now.",
                        },
                    ]
                    continue
                decision = PlannerDecision(thought=decision.thought, action="finish_research")

            if decision.action == "finish_research":
                gaps = self._research_gaps(state)
                if gaps and gap_nudges < 2 and step_count < max_steps:
                    gap_nudges += 1
                    messages = messages + [
                        {"role": "assistant", "content": raw_text[:600]},
                        {
                            "role": "user",
                            "content": (
                                "You cannot finish_research yet. Still needed: "
                                + "; ".join(gaps)
                                + ". Choose action=call_tool for the next step now with valid arguments (or action=refuse if the request is genuinely impossible). Reply with ONLY the JSON decision object."
                            ),
                        },
                    ]
                    continue
            break

        assert decision is not None
        total_ms = (time.perf_counter() - t0) * 1000.0
        thought = decision.thought or ""
        action = decision.action
        normalized = {k: v for k, v in decision.model_dump().items() if v not in (None, "", {})}
        raw_for_history = json.dumps(normalized, ensure_ascii=False)

        if action == "call_tool" and step_count >= max_steps:
            action = "finish_research"
            thought = (thought + " [step cap reached]").strip()
            decision = PlannerDecision(thought=thought, action="finish_research")

        base_usage = usage
        base_breakdown = breakdown

        if action == "call_tool":
            label = f"Step {step_count + 1}/{max_steps}: call {decision.tool}"
            steps = self._step(
                state, "plan", label, detail=thought, started=started, latency_ms=total_ms,
                data={"step": step_count + 1, "action": action, "tool": decision.tool, "args": decision.args, "thought": thought},
            )
            entry = {"step": step_count + 1, "action": action, "tool": decision.tool, "args": decision.args, "thought": thought}
            return {
                "pending_decision": {"tool": decision.tool, "args": decision.args, "thought": thought, "raw": raw_for_history},
                "next_route": "tool_call",
                "planner_messages": messages,
                "planner_decisions": decisions + [entry],
                "usage": base_usage,
                "latency_breakdown": base_breakdown,
                "trace_steps": steps,
                "nudge_count": int(state.get("nudge_count") or 0) + gap_nudges,
            }

        if action == "clarify":
            q = decision.question or "Could you share a bit more about your trip?"
            steps = self._step(state, "plan", "Planner asked for one clarification", detail=thought or q, started=started, latency_ms=total_ms, data={"question": q, "thought": thought})
            entry = {"step": step_count, "action": action, "question": q, "thought": thought}
            return {
                "status": "needs_clarification", "clarifying_question": q, "next_route": "respond",
                "planner_messages": messages, "planner_decisions": decisions + [entry],
                "usage": base_usage, "latency_breakdown": base_breakdown, "trace_steps": steps,
            }

        if action == "refuse":
            reason = decision.reason or "This trip cannot be planned as stated."
            steps = self._step(state, "plan", "Planner flagged the request as not feasible", detail=reason, started=started, latency_ms=total_ms, data={"reason": reason, "thought": thought})
            entry = {"step": step_count, "action": action, "reason": reason, "thought": thought}
            return {
                "status": "refused", "refusal_reason": reason, "next_route": "respond",
                "planner_messages": messages, "planner_decisions": decisions + [entry],
                "usage": base_usage, "latency_breakdown": base_breakdown, "trace_steps": steps,
            }

        # finish_research -> draft
        gaps = self._research_gaps(state)
        steps = self._step(state, "plan", "Research complete", detail=thought, started=started, latency_ms=total_ms, data={"action": "finish_research", "thought": thought, "remaining_gaps": gaps})
        entry = {"step": step_count, "action": "finish_research", "thought": thought}
        return {
            "pending_decision": None, "next_route": "draft", "planner_messages": messages,
            "planner_decisions": decisions + [entry], "usage": base_usage, "latency_breakdown": base_breakdown,
            "trace_steps": steps,
            "nudge_count": int(state.get("nudge_count") or 0) + gap_nudges,
        }

    def route_after_plan(self, state: AgentState) -> str:
        if state.get("status") in ("error", "needs_clarification", "refused"):
            return "respond"
        if state.get("next_route") == "tool_call" and state.get("pending_decision"):
            return "tool_call"
        return "draft"

    # ------------------------------------------------------------- tool_call
    async def tool_call(self, state: AgentState) -> dict[str, Any]:
        decision = state.get("pending_decision") or {}
        name = str(decision.get("tool") or "")
        raw_args = dict(decision.get("args") or {})
        step_no = int(state.get("step_count") or 0) + 1

        # Deterministic guardrails for critical numeric args (never let the model drop the cap).
        if name == "calculate_trip_budget":
            limit = raw_args.get("limit")
            if (limit is None or limit == 0) and self.ctx.limit is not None:
                raw_args["limit"] = self.ctx.limit
            if not raw_args.get("currency"):
                raw_args["currency"] = self.ctx.currency
        if name == "get_distance_and_travel_time" and not raw_args.get("origin"):
            fallback_origin = self.ctx.hints.origin or self.ctx.profile.home_city
            if fallback_origin:
                raw_args["origin"] = fallback_origin

        started_at = utcnow()
        outcome = await self.ctx.toolkit.execute(
            name, raw_args, user_id=self.ctx.user_id, now=self.ctx.now, mocks=self.ctx.mocks
        )
        obs_id = f"T{step_no}"
        obs = observation_from_outcome(outcome, obs_id, started_at)
        call = ToolCallRecord(
            id=obs_id, step=step_no, tool=name, args_raw=decision.get("args") or {}, args=outcome.args,
            args_valid=outcome.args_valid, validation_error=outcome.validation_error, ok=outcome.ok,
            error=outcome.error, latency_ms=outcome.latency_ms, started_at=started_at,
        )
        self._emit({"type": "tool_result", "run_id": self.ctx.run_id, "observation": obs.model_dump(mode="json")})
        return {
            "pending_observation": obs.model_dump(mode="json"),
            "tool_calls": list(state.get("tool_calls") or []) + [call.model_dump(mode="json")],
            "observations": list(state.get("observations") or []) + [obs.model_dump(mode="json")],
            "step_count": step_no,
        }

    # ---------------------------------------------------------------- observe
    async def observe(self, state: AgentState) -> dict[str, Any]:
        settings = self.ctx.settings
        obs = state.get("pending_observation") or {}
        decision = state.get("pending_decision") or {}
        step_no = int(state.get("step_count") or 0)
        max_steps = int(settings.max_steps)

        limitations = list(state.get("limitations") or [])
        for note in obs.get("limitations") or []:
            if note not in limitations:
                limitations.append(note)

        retrieved = list(state.get("retrieved") or [])
        memory_obs_llm = dict(state.get("memory_obs_llm") or {})
        content = obs.get("llm_content") or ""

        if obs.get("tool") == "search_personal_memory" and obs.get("ok"):
            data = obs.get("data") or {}
            hits = data.get("memories") or []
            existing: dict[str, str] = {}
            for m in retrieved:
                existing.setdefault(m["memory_id"], m["ref"])
            lines: list[str] = []
            skipped = 0
            for h in hits:
                mid = h.get("memory_id")
                if not mid:
                    continue
                if mid not in existing:
                    if len(retrieved) >= int(settings.max_memories):
                        skipped += 1
                        continue
                    ref = f"M{len(retrieved) + 1}"
                    try:
                        new_mem = RetrievedMemory.model_validate(
                            {
                                "ref": ref, "memory_id": mid, "chunk_id": f"{obs.get('id')}::{mid}",
                                "user_id": self.ctx.user_id, "doc_type": h.get("doc_type"), "title": h.get("title", ""),
                                "text": h.get("text", ""), "date": h.get("date"), "source": "search_personal_memory",
                                "metadata": h.get("metadata") or {}, "similarity": h.get("similarity", 0.0),
                                "recency": h.get("recency", 0.0), "score": h.get("score", 0.0), "rank": len(retrieved) + 1,
                            }
                        )
                    except Exception:
                        skipped += 1
                        continue
                    retrieved.append(new_mem.model_dump(mode="json"))
                    existing[mid] = ref
                ref = existing[mid]
                lines.append(f"[{ref}] ({h.get('doc_type')}, {str(h.get('date'))[:10]}) {h.get('title')}\n{h.get('text')}")
            if not hits:
                content = "No active memories matched. Do not invent memories."
            else:
                content = "Personal memory matches (use these refs):\n" + "\n\n".join(lines)
                if skipped:
                    content += f"\n\n(Memory context cap of {settings.max_memories} reached; {skipped} more match(es) were not added.)"
            memory_obs_llm[obs.get("id", "T?")] = content

        messages = list(state.get("planner_messages") or [])
        if decision:
            messages.append({"role": "assistant", "content": decision.get("raw") or json.dumps({"action": "call_tool", "tool": obs.get("tool")})})
            messages.append(
                {
                    "role": "user",
                    "content": observation_message(
                        obs_id=str(obs.get("id") or f"T{step_no}"), tool=str(obs.get("tool") or "tool"),
                        ok=bool(obs.get("ok")), summary=str(obs.get("summary") or ""), content=content or "",
                        step_no=step_no, max_steps=max_steps, error=obs.get("error"),
                    ),
                }
            )

        label = str(obs.get("summary") or f"{obs.get('tool')} finished")
        detail = (
            "args: " + json.dumps(obs.get("args") or {}, ensure_ascii=False)
            if obs.get("ok")
            else f"error: {obs.get('error')}"
        )
        steps = self._step(
            state, "tool_call", label, detail=detail, started=_parse_dt(obs.get("started_at")),
            latency_ms=float(obs.get("latency_ms") or 0.0),
            data={
                "obs_id": obs.get("id"), "tool": obs.get("tool"), "ok": obs.get("ok"), "args": obs.get("args"),
                "latency_ms": obs.get("latency_ms"), "error": obs.get("error"),
                "injection_flags": obs.get("injection_flags") or [], "untrusted": obs.get("untrusted", False),
            },
        )
        return {
            "planner_messages": messages,
            "limitations": limitations,
            "retrieved": retrieved,
            "memory_obs_llm": memory_obs_llm,
            "trace_steps": steps,
        }

    def route_after_observe(self, state: AgentState) -> str:
        if int(state.get("step_count") or 0) >= int(self.ctx.settings.max_steps):
            return "draft"
        return "plan"

    # ----------------------------------------------------------------- draft
    async def draft(self, state: AgentState) -> dict[str, Any]:
        settings = self.ctx.settings
        started = utcnow()
        t0 = time.perf_counter()
        revision = bool(state.get("revision_feedback"))
        observations = list(state.get("observations") or [])
        budget_obs = self._budget_observation(observations)
        usage = dict(state.get("usage") or {})
        breakdown = dict(state.get("latency_breakdown") or {})
        revisions = int(state.get("revision_attempts") or 0)

        user_prompt = draft_user_prompt(
            profile=self.ctx.profile,
            prompt=self.ctx.prompt,
            hints=self.ctx.hints,
            memories=list(state.get("retrieved") or []),
            observations=observations,
            memory_obs_llm=state.get("memory_obs_llm") or {},
            limitations=list(state.get("limitations") or []),
            currency=self.ctx.currency,
            today=self.ctx.today,
            budget_ref=budget_obs["id"] if budget_obs else None,
            days_expected=self._expected_days(),
            revision_feedback=state.get("revision_feedback") or None,
            previous_draft=state.get("previous_draft") if revision else None,
        )
        messages = [
            {"role": "system", "content": draft_system_prompt(self.ctx.profile)},
            {"role": "user", "content": user_prompt},
        ]
        schema = DRAFT_JSON_SCHEMA if settings.llm_json_schema else None
        phase = "revision" if revision else "draft"
        repairs = 0
        raw = ""
        draft_obj: DraftItinerary | None = None
        err: str | None = None

        try:
            resp, usage, breakdown = await self._chat(
                messages, phase=phase, usage=usage, breakdown=breakdown, json_mode=True, json_schema=schema,
                temperature=0.25, num_predict=settings.llm_num_predict_draft,
            )
            raw = resp.content or ""
            draft_obj, err = parse_draft_json(raw)
            while draft_obj is None and repairs < int(settings.max_draft_repairs):
                repairs += 1
                repair_msgs = messages + [
                    {"role": "assistant", "content": raw[:500] or "(empty reply)"},
                    repair_message(raw, err or "invalid output"),
                ]
                resp, usage, breakdown = await self._chat(
                    repair_msgs, phase="repair", usage=usage, breakdown=breakdown, json_mode=True,
                    json_schema=schema, temperature=0.1, num_predict=settings.llm_num_predict_draft,
                )
                raw = resp.content or ""
                draft_obj, err = parse_draft_json(raw)
        except LLMError as exc:
            total_ms = (time.perf_counter() - t0) * 1000.0
            steps = self._step(state, "draft", "Drafting failed: LLM error", detail=str(exc), started=started, latency_ms=total_ms, data={"error": str(exc)})
            return {"status": "error", "error": str(exc), "next_route": "respond", "usage": usage, "latency_breakdown": breakdown, "trace_steps": steps}

        total_ms = (time.perf_counter() - t0) * 1000.0
        if draft_obj is None:
            steps = self._step(
                state, "draft", "Draft failed schema validation", detail=(err or "")[:300], started=started,
                latency_ms=total_ms, data={"error": err, "repairs": repairs},
            )
            new_revisions = revisions + (1 if revision else 0)
            return {
                "status": "error",
                "error": f"Could not produce a valid itinerary JSON after {repairs} repair attempt(s): {err}",
                "trace_steps": steps, "usage": usage, "latency_breakdown": breakdown, "draft_repairs": repairs,
                "revision_attempts": new_revisions,
            }

        draft_dict = draft_obj.model_dump(mode="json")
        n_items = sum(len(d.items) for d in draft_obj.days)
        verb = "Revised" if revision else "Drafted"
        label = f"{verb} {len(draft_obj.days)}-day itinerary ({n_items} items)"
        steps = self._step(
            state, "revise" if revision else "draft", label, detail=draft_obj.title, started=started, latency_ms=total_ms,
            data={"repairs": repairs, "title": draft_obj.title, "days": len(draft_obj.days), "items": n_items, "revision": revision},
        )
        return {
            "draft": draft_dict,
            "draft_raw": raw,
            "draft_repairs": int(state.get("draft_repairs") or 0) + repairs,
            "status": "running",
            "error": None,
            "next_route": "verify",
            "revision_attempts": revisions + (1 if revision else 0),
            "revision_feedback": [],
            "trace_steps": steps,
            "usage": usage,
            "latency_breakdown": breakdown,
        }

    def route_after_draft(self, state: AgentState) -> str:
        if state.get("status") == "error" or not state.get("draft"):
            return "respond"
        return "verify"

    # ---------------------------------------------------------------- verify
    async def verify(self, state: AgentState) -> dict[str, Any]:
        """Deterministic verifier pass: grounding + hard constraints + revision feedback."""
        started = utcnow()
        t0 = time.perf_counter()
        settings = self.ctx.settings
        draft = DraftItinerary.model_validate(state["draft"])
        attempts = int(state.get("revision_attempts") or 0)

        result = verify_draft(
            draft,
            observations=list(state.get("observations") or []),
            retrieved=list(state.get("retrieved") or []),
            profile=self.ctx.profile,
            hints=self.ctx.hints,
            limit=self.ctx.limit,
            currency=self.ctx.currency,
            limit_source=self.ctx.limit_source,
            today=self.ctx.today,
            revision_attempts=attempts,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        feedback = revision_feedback(result)
        hard = result.hard_violations
        can_revise = bool(hard) and attempts < int(settings.max_revisions)

        data = {
            "passed": result.passed,
            "verified": result.verified,
            "total": result.total,
            "unverified": len(result.unverified_claims),
            "violations": len(result.constraint_violations),
            "hard_violations": len(hard),
            "budget_matches_tool": result.budget_matches_tool,
            "revisions_used": result.revisions_used,
            "notes": result.notes,
        }

        if can_revise:
            label = f"Verification found {len(hard)} hard issue(s): revising"
            detail = "; ".join(v.detail for v in hard)[:300]
            steps = self._step(state, "verify", label, detail=detail, started=started, latency_ms=latency_ms, data=data)
            return {
                "verification": result.model_dump(mode="json"),
                "next_route": "draft",
                "revision_feedback": feedback,
                "previous_draft": state.get("draft"),
                "trace_steps": steps,
            }

        label = f"Verified: {result.verified}/{result.total} claims · {len(result.constraint_violations)} constraint violations"
        detail = "; ".join(result.notes)[:300] or ("All checks passed." if result.passed else "Verification completed with findings.")
        steps = self._step(state, "verify", label, detail=detail, started=started, latency_ms=latency_ms, data=data)
        return {
            "verification": result.model_dump(mode="json"),
            "next_route": "respond",
            "revision_feedback": [],
            "trace_steps": steps,
        }

    def route_after_verify(self, state: AgentState) -> str:
        if state.get("next_route") == "draft" and int(state.get("revision_attempts") or 0) < int(self.ctx.settings.max_revisions):
            return "draft"
        return "respond"

    # --------------------------------------------------------------- respond
    def _finalize(self, state: AgentState) -> tuple[Itinerary, list[str], list[str]]:
        ctx = self.ctx
        draft = DraftItinerary.model_validate(state["draft"])
        retrieved = list(state.get("retrieved") or [])
        observations = list(state.get("observations") or [])
        valid_tool_refs = {o.get("id") for o in observations}

        ref_to_memory: dict[str, dict[str, Any]] = {m["ref"]: m for m in retrieved if m.get("ref")}
        memory_by_id: dict[str, dict[str, Any]] = {}
        for m in retrieved:
            memory_by_id.setdefault(m["memory_id"], m)

        dropped: list[str] = []

        def resolve_ref(ref: str) -> str | None:
            r = str(ref or "").strip()
            if not r:
                return None
            m = re.fullmatch(r"[\[\(]?\s*([MT]\s*\d+)\s*[\]\)]?", r, flags=re.I)
            if m:
                r = m.group(1).replace(" ", "").upper()
            if r.startswith("memory:"):
                mid = r[len("memory:"):]
                return r if mid in memory_by_id else None
            if r.startswith("tool:"):
                tid = r[len("tool:"):].upper()
                return f"tool:{tid}" if tid in valid_tool_refs else None
            if r in ref_to_memory:
                return f"memory:{ref_to_memory[r]['memory_id']}"
            if r in memory_by_id:
                return f"memory:{r}"
            if r in valid_tool_refs:
                return f"tool:{r}"
            return None

        cited_memory_ids: list[str] = []
        for day in draft.days:
            for item in day.items:
                resolved: list[str] = []
                for ref in item.source_refs:
                    canon = resolve_ref(ref)
                    if canon is None:
                        dropped.append(str(ref))
                    elif canon not in resolved:
                        resolved.append(canon)
                item.source_refs = resolved
                for canon in resolved:
                    if canon.startswith("memory:"):
                        mid = canon[len("memory:"):]
                        if mid not in cited_memory_ids:
                            cited_memory_ids.append(mid)

        extra_limits: list[str] = []
        extra_assumptions: list[str] = []

        # Authoritative budget: always the deterministic tool output when available.
        budget_obs = self._budget_observation(observations)
        if budget_obs is not None and budget_obs.get("ok"):
            data = budget_obs.get("data") or {}
            bd = data.get("breakdown") or {}
            tool_budget = BudgetSummary(
                currency=str(data.get("currency") or ctx.currency),
                transport=bd.get("transport", 0), stay=bd.get("stay", 0), food=bd.get("food", 0),
                activities=bd.get("activities", 0), buffer=bd.get("buffer", 0),
                total=bd.get("total", data.get("total", 0)), limit=data.get("limit"),
                within_budget=data.get("within_budget"), per_day=data.get("per_day"),
                source_ref=f"tool:{budget_obs['id']}",
            )
            if draft.budget is not None:
                differs = any(
                    abs(float(getattr(tool_budget, f) or 0) - float(getattr(draft.budget, f) or 0)) > 0.5
                    for f in ("transport", "stay", "food", "activities", "buffer", "total")
                )
                if differs:
                    extra_limits.append("Budget figures were taken from calculate_trip_budget, not from the draft's own numbers.")
            budget = tool_budget
        elif draft.budget is not None:
            budget = draft.budget.model_copy(update={"currency": draft.budget.currency or ctx.currency})
            budget.source_ref = resolve_ref(budget.source_ref) if budget.source_ref else None
            calc_note = "Budget was not computed by the deterministic calculator; treat all amounts as estimates."
            if calc_note not in extra_limits:
                extra_limits.append(calc_note)
        else:
            budget = BudgetSummary(currency=ctx.currency, limit=ctx.limit)
            extra_limits.append("Budget was not computed by the deterministic calculator; treat all amounts as estimates.")
        if budget.limit is None and ctx.limit is not None and budget_obs is None:
            budget.limit = ctx.limit
            budget.within_budget = budget.total <= ctx.limit

        # memories_used: normalise the draft list, then add any memory cited in items.
        used: list[MemoryUse] = []
        seen: set[str] = set()
        for mu in draft.memories_used:
            key = str(mu.memory_id or "").strip()
            m = ref_to_memory.get(key) or memory_by_id.get(key) or memory_by_id.get(key.replace("memory:", ""))
            if m is None:
                if key:
                    dropped.append(key)
                continue
            mid = m["memory_id"]
            if mid in seen:
                continue
            seen.add(mid)
            used.append(MemoryUse(memory_id=mid, title=m.get("title", ""), doc_type=m.get("doc_type"), why=mu.why or "Used while planning", ref=m.get("ref")))
        for mid in cited_memory_ids:
            if mid in seen or mid not in memory_by_id:
                continue
            m = memory_by_id[mid]
            seen.add(mid)
            used.append(MemoryUse(memory_id=mid, title=m.get("title", ""), doc_type=m.get("doc_type"), why="Cited in the itinerary", ref=m.get("ref")))

        assumptions = list(draft.assumptions)
        lower_assumptions = " ".join(assumptions).lower()
        if ctx.limit is not None:
            if "budget cap" not in lower_assumptions and "daily budget" not in lower_assumptions:
                if ctx.hints.budget_limit is not None:
                    extra_assumptions.append(f"Budget cap taken from the request: {format_money(ctx.limit, ctx.currency)} for the whole trip.")
                else:
                    extra_assumptions.append(
                        f"Budget cap set from your profile: {format_money(ctx.profile.daily_budget, ctx.currency)}/day × {ctx.hints.days} days = {format_money(ctx.limit, ctx.currency)}."
                    )
        origin = draft.origin
        origin_mentioned = ("origin" in lower_assumptions) or ("home city" in lower_assumptions) or ("hometown" in lower_assumptions)
        if not origin:
            origin = ctx.hints.origin or ctx.profile.home_city or None
        if (
            ctx.hints.origin is None
            and ctx.profile.home_city
            and origin
            and origin.strip().lower() == ctx.profile.home_city.strip().lower()
            and not origin_mentioned
        ):
            extra_assumptions.append(f"Origin assumed as your home city {ctx.profile.home_city} (it was not stated in the request).")

        if dropped:
            uniq = _dedupe(dropped)
            extra_limits.append(
                "Ignored unknown source reference(s) cited by the draft: " + ", ".join(uniq[:6]) + ("…" if len(uniq) > 6 else "")
            )

        limitations = _dedupe(list(draft.limitations) + extra_limits)
        itinerary = Itinerary(
            **{
                **draft.model_dump(),
                "origin": origin,
                "user_id": ctx.user_id,
                "budget": budget,
                "memories_used": [u.model_dump() for u in used],
                "assumptions": _dedupe(assumptions + extra_assumptions),
                "limitations": limitations,
            }
        )
        return itinerary, extra_limits, extra_assumptions

    async def respond(self, state: AgentState) -> dict[str, Any]:
        started = utcnow()
        status = str(state.get("status") or "running")
        limitations = list(state.get("limitations") or [])

        if status == "needs_clarification":
            q = state.get("clarifying_question") or "Could you share a bit more about your trip?"
            steps = self._step(state, "respond", "Asked one clarifying question", detail=q, started=started, data={"clarifying_question": q})
            return {"status": "needs_clarification", "clarifying_question": q, "trace_steps": steps, "limitations": limitations}

        if status == "refused":
            reason = state.get("refusal_reason") or "This trip cannot be planned as stated."
            steps = self._step(state, "refuse", "Declined: request cannot be planned as stated", detail=reason, started=started, data={"refusal_reason": reason})
            return {"status": "refused", "refusal_reason": reason, "trace_steps": steps, "limitations": limitations}

        if status == "error" or state.get("error") or not state.get("draft"):
            err = state.get("error") or "The agent could not produce an itinerary."
            steps = self._step(state, "respond", "Could not complete the plan", detail=str(err)[:300], started=started, data={"error": str(err)})
            return {"status": "error", "error": str(err), "trace_steps": steps, "limitations": limitations}

        try:
            itinerary, extra_limits, _ = self._finalize(state)
            merged = _dedupe(limitations + list(itinerary.limitations) + extra_limits)
            if state.get("verification"):
                from app.schemas.verification import VerificationResult

                verification = VerificationResult.model_validate(state["verification"])
                merged = _dedupe(merged + verification_limitations(verification))
            itinerary.limitations = merged
        except Exception as exc:  # defensive: never let finalisation crash the run
            err = f"Failed to finalise the itinerary: {type(exc).__name__}: {exc}"
            steps = self._step(state, "respond", "Could not complete the plan", detail=err[:300], started=started, data={"error": err})
            return {"status": "error", "error": err, "trace_steps": steps, "limitations": limitations}

        steps = self._step(
            state, "respond", "Itinerary ready", detail=itinerary.title, started=started,
            data={"title": itinerary.title, "total": itinerary.budget.total, "limit": itinerary.budget.limit, "currency": itinerary.budget.currency},
        )
        return {
            "status": "ok",
            "itinerary": itinerary.model_dump(mode="json"),
            "limitations": merged,
            "trace_steps": steps,
            "next_route": "respond",
        }

    # ----------------------------------------------------------------- graph
    def build(self):
        g = StateGraph(AgentState)
        g.add_node("precheck", self.precheck)
        g.add_node("retrieve", self.retrieve)
        g.add_node("plan", self.plan)
        g.add_node("tool_call", self.tool_call)
        g.add_node("observe", self.observe)
        g.add_node("draft", self.draft)
        g.add_node("verify", self.verify)
        g.add_node("respond", self.respond)

        g.set_entry_point("precheck")
        g.add_conditional_edges("precheck", self.route_after_precheck, {"retrieve": "retrieve", "respond": "respond"})
        g.add_edge("retrieve", "plan")
        g.add_conditional_edges("plan", self.route_after_plan, {"tool_call": "tool_call", "draft": "draft", "respond": "respond"})
        g.add_edge("tool_call", "observe")
        g.add_conditional_edges("observe", self.route_after_observe, {"plan": "plan", "draft": "draft"})
        g.add_conditional_edges("draft", self.route_after_draft, {"verify": "verify", "respond": "respond"})
        g.add_conditional_edges("verify", self.route_after_verify, {"draft": "draft", "respond": "respond"})
        g.add_edge("respond", END)
        return g.compile()
