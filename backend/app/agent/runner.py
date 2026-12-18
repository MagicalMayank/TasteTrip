"""AgentRunner: loads profile/memories, runs the LangGraph trip agent, returns an AgentResult."""
from __future__ import annotations

import time
import uuid
from datetime import date, datetime, timezone
from typing import Any, Callable

from app.agent.graph import RunContext, TripGraph
from app.agent.hints import effective_budget_limit, extract_request_hints
from app.agent.llm import LLMAdapter, LLMError, make_adapter
from app.agent.state import AgentState
from app.config import Settings, get_settings
from app.schemas.itinerary import Itinerary
from app.schemas.memory import MemoryConflict, RetrievedMemory
from app.schemas.profile import UserProfile, make_blank_profile
from app.schemas.tools import Observation, ToolCallRecord
from app.schemas.trace import AgentResult, Trace, TraceStep
from app.schemas.verification import VerificationResult
from app.tools.base import utcnow
from app.tools.registry import AgentToolkit


class AgentRunner:
    """High-level entry point shared by the CLI, the FastAPI layer and the eval harness."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        adapter: LLMAdapter | None = None,
        toolkit: AgentToolkit | None = None,
        model: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._adapter = adapter
        self._model_spec = model or self.settings.model
        self.toolkit = toolkit or AgentToolkit(self.settings)
        self._owns_adapter = adapter is None
        self._owns_toolkit = toolkit is None

    @property
    def adapter(self) -> LLMAdapter:
        if self._adapter is None:
            self._adapter = make_adapter(self._model_spec, self.settings)
        return self._adapter

    @property
    def model_name(self) -> str:
        try:
            return self.adapter.model or self._model_spec
        except LLMError:
            return self._model_spec

    async def aclose(self) -> None:
        if self._adapter is not None and self._owns_adapter:
            await self._adapter.aclose()
        if self._owns_toolkit:
            await self.toolkit.aclose()

    async def run(
        self,
        prompt: str,
        user_id: str | None = None,
        *,
        profile: UserProfile | None = None,
        mocks: dict[str, Any] | None = None,
        today: date | None = None,
        now: datetime | None = None,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentResult:
        prompt = (prompt or "").strip()
        user_id = user_id or self.settings.default_user
        now = now or utcnow()
        today = today or now.date()
        run_id = uuid.uuid4().hex[:12]
        t_start = time.perf_counter()

        if profile is None:
            profile = self.toolkit.store.get_profile(user_id)
        if profile is None:
            profile = make_blank_profile(user_id)
            self.toolkit.store.ensure_user(user_id, profile=profile)

        hints = extract_request_hints(prompt, profile, today)
        limit, limit_source = effective_budget_limit(hints, profile, hints.days)
        currency = (hints.currency or profile.currency or "INR").upper()

        if event_sink is not None:
            try:
                event_sink(
                    {
                        "type": "run_start",
                        "run_id": run_id,
                        "user_id": user_id,
                        "model": self.model_name,
                        "prompt": prompt,
                        "max_steps": self.settings.max_steps,
                    }
                )
            except Exception:
                pass

        ctx = RunContext(
            settings=self.settings,
            adapter=self.adapter,
            toolkit=self.toolkit,
            prompt=prompt,
            user_id=user_id,
            profile=profile,
            hints=hints,
            today=today,
            now=now,
            mocks=dict(mocks or {}),
            sink=event_sink,
            limit=limit,
            limit_source=limit_source,
            currency=currency,
            run_id=run_id,
            t_start=t_start,
        )
        initial: AgentState = {
            "status": "running",
            "next_route": "",
            "clarifying_question": None,
            "refusal_reason": None,
            "error": None,
            "retrieved": [],
            "conflicts": [],
            "planner_messages": [],
            "planner_decisions": [],
            "pending_decision": None,
            "pending_observation": None,
            "step_count": 0,
            "tool_calls": [],
            "observations": [],
            "memory_obs_llm": {},
            "draft_raw": None,
            "draft_repairs": 0,
            "draft": None,
            "previous_draft": None,
            "itinerary": None,
            "verification": None,
            "revision_attempts": 0,
            "revision_feedback": [],
            "limitations": [],
            "trace_steps": [],
            "usage": {},
            "latency_breakdown": {},
            "nudge_count": 0,
        }

        graph = TripGraph(ctx).build()
        try:
            final: AgentState = await graph.ainvoke(initial)
        except LLMError as exc:
            final = dict(initial)  # type: ignore[assignment]
            final["status"] = "error"
            final["error"] = str(exc)
        except Exception as exc:  # last-resort guard: always return a structured result
            final = dict(initial)  # type: ignore[assignment]
            final["status"] = "error"
            final["error"] = f"{type(exc).__name__}: {exc}"

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        usage = dict(final.get("usage") or {})
        breakdown = dict(final.get("latency_breakdown") or {})
        breakdown["total"] = round(latency_ms, 1)

        status = str(final.get("status") or "error")
        if status not in ("ok", "needs_clarification", "refused", "error"):
            status = "error"

        try:
            itinerary = Itinerary.model_validate(final["itinerary"]) if final.get("itinerary") else None
        except Exception:
            itinerary = None
        try:
            verification = (
                VerificationResult.model_validate(final["verification"]) if final.get("verification") else None
            )
        except Exception:
            verification = None

        retrieved: list[RetrievedMemory] = []
        for m in final.get("retrieved") or []:
            try:
                retrieved.append(RetrievedMemory.model_validate(m))
            except Exception:
                pass
        conflicts: list[MemoryConflict] = []
        for c in final.get("conflicts") or []:
            try:
                conflicts.append(MemoryConflict.model_validate(c))
            except Exception:
                pass
        tool_calls: list[ToolCallRecord] = []
        for tc in final.get("tool_calls") or []:
            try:
                tool_calls.append(ToolCallRecord.model_validate(tc))
            except Exception:
                pass
        observations: list[Observation] = []
        for o in final.get("observations") or []:
            try:
                observations.append(Observation.model_validate(o))
            except Exception:
                pass
        steps: list[TraceStep] = []
        for s in final.get("trace_steps") or []:
            try:
                steps.append(TraceStep.model_validate(s))
            except Exception:
                pass

        limitations: list[str] = []
        for item in list(final.get("limitations") or []) + (list(itinerary.limitations) if itinerary else []):
            text = str(item).strip()
            if text and text not in limitations:
                limitations.append(text)
        if itinerary is not None:
            itinerary.limitations = list(limitations)

        trace = Trace(
            run_id=run_id,
            created_at=now if now.tzinfo else now.replace(tzinfo=timezone.utc),
            model=self.model_name,
            prompt=prompt,
            user_id=user_id,
            today=today.isoformat(),
            status=status,  # type: ignore[arg-type]
            steps=steps,
            planner_steps=int(final.get("step_count") or 0),
            max_steps=int(self.settings.max_steps),
            planner_decisions=list(final.get("planner_decisions") or []),
            retrieved_memories=retrieved,
            memory_conflicts=conflicts,
            tool_calls=tool_calls,
            observations=observations,
            verification=verification,
            itinerary=itinerary,
            clarifying_question=final.get("clarifying_question"),
            refusal_reason=final.get("refusal_reason"),
            error=final.get("error"),
            limitations=limitations,
            latency_ms=round(latency_ms, 1),
            latency_breakdown=breakdown,
            token_usage={
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)),
            },
            llm_calls=int(usage.get("llm_calls", 0)),
        )
        result = AgentResult(
            status=status,  # type: ignore[arg-type]
            clarifying_question=final.get("clarifying_question"),
            refusal_reason=final.get("refusal_reason"),
            error=final.get("error"),
            itinerary=itinerary if status == "ok" else None,
            verification=verification if status == "ok" else None,
            trace=trace,
        )
        if event_sink is not None:
            try:
                event_sink({"type": "final", "run_id": run_id, "result": result.model_dump(mode="json")})
            except Exception:
                pass
        return result
