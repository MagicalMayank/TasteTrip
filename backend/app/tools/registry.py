"""Tool registry / toolkit: Pydantic validation, 8s timeout, graceful fallbacks, mocks."""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from app.config import Settings, get_settings
from app.memory.embeddings import Embedder
from app.memory.retrieval import MemoryRetriever
from app.memory.store import TravelMemoryStore
from app.schemas.tools import Observation, ToolOutcome
from app.tools.base import BaseTool, RawToolResult, ToolContext, compact_json, utcnow
from app.tools.budget import BudgetTool
from app.tools.distance import DistanceTool
from app.tools.http import HttpClient
from app.tools.memory_search import MemorySearchTool
from app.tools.weather import WeatherTool
from app.tools.web_search import WebSearchTool


class ToolMockFailure(RuntimeError):
    """Raised when a mock explicitly simulates a failed tool call."""


def default_tools() -> list[BaseTool]:
    return [MemorySearchTool(), WeatherTool(), DistanceTool(), BudgetTool(), WebSearchTool()]


class AgentToolkit:
    """Owns the tools plus the shared store/retriever/HTTP client."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        store: TravelMemoryStore | None = None,
        retriever: MemoryRetriever | None = None,
        embedder: Embedder | None = None,
        tools: list[BaseTool] | None = None,
        http: HttpClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder
        self.store = store or TravelMemoryStore(self.settings, embedder=embedder)
        self.retriever = retriever or MemoryRetriever(self.store, self.settings, embedder=embedder)
        self.tools: dict[str, BaseTool] = {t.name: t for t in (tools if tools is not None else default_tools())}
        self._http = http
        self._owns_http = http is None

    # ----------------------------------------------------------------- http
    @property
    def http(self) -> HttpClient:
        if self._http is None:
            self._http = HttpClient(
                self.settings.cache_dir,
                user_agent=self.settings.http_user_agent,
                timeout_s=self.settings.http_timeout_s,
            )
        return self._http

    async def aclose(self) -> None:
        if self._http is not None and self._owns_http:
            await self._http.aclose()
            self._http = None

    # -------------------------------------------------------------- prompts
    def tool_specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self.tools.values()]

    def tool_names(self) -> list[str]:
        return list(self.tools.keys())

    # ------------------------------------------------------------- context
    def context(self, user_id: str, *, now: datetime | None = None, mocks: dict[str, Any] | None = None) -> ToolContext:
        return ToolContext(
            user_id=user_id,
            settings=self.settings,
            store=self.store,
            retriever=self.retriever,
            http=self._http,
            now=now or utcnow(),
            mocks=dict(mocks or {}),
        )

    # ------------------------------------------------------------- execute
    async def execute(
        self,
        name: str,
        raw_args: Any,
        *,
        user_id: str,
        now: datetime | None = None,
        mocks: dict[str, Any] | None = None,
    ) -> ToolOutcome:
        tool = self.tools.get(name)
        if tool is None:
            msg = f"unknown tool '{name}'. Available tools: {', '.join(self.tools)}"
            return ToolOutcome(ok=False, tool=str(name), error=msg, summary=f"Unknown tool: {name}", args_valid=False, validation_error=msg)

        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except ValueError:
                raw_args = None
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            msg = "tool arguments must be a JSON object"
            return ToolOutcome(ok=False, tool=name, error=msg, summary=f"Invalid args for {name}", args_valid=False, validation_error=msg)

        try:
            args = tool.args_model.model_validate(raw_args)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'args'}: {err['msg']}" for err in exc.errors()
            )
            msg = f"Invalid arguments for {name}: {details}"
            return ToolOutcome(ok=False, tool=name, args_raw=raw_args, error=msg, summary=f"Invalid args for {name}", args_valid=False, validation_error=details)

        validated = args.model_dump(mode="json")
        ctx = self.context(user_id, now=now, mocks=mocks)
        if not (mocks and name in mocks):
            ctx.http = self.http  # real execution may need the network client
        started_at = utcnow()
        t0 = time.perf_counter()
        timeout_s = float(self.settings.tool_timeout_s)
        try:
            raw = await asyncio.wait_for(self._invoke(tool, args, validated, ctx, mocks or {}), timeout=timeout_s)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return ToolOutcome(
                ok=True,
                tool=name,
                data=raw.data,
                summary=raw.summary,
                limitations=list(raw.limitations),
                untrusted=raw.untrusted,
                llm_content=raw.llm_content or compact_json(raw.data, self.settings.max_tool_outputs_chars),
                injection_flags=list(raw.injection_flags),
                latency_ms=round(latency_ms, 1),
                args=validated,
                args_valid=True,
            )
        except asyncio.TimeoutError:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            note = tool.fallback_note or f"{tool.name} failed; plan made without it."
            return ToolOutcome(
                ok=False,
                tool=name,
                error=f"timed out after {timeout_s:g}s",
                summary=f"{tool.label or name} unavailable (timeout)",
                limitations=[note],
                latency_ms=round(latency_ms, 1),
                args=validated,
                args_valid=True,
            )
        except Exception as exc:  # graceful fallback for ANY tool failure
            latency_ms = (time.perf_counter() - t0) * 1000.0
            note = tool.fallback_note or f"{tool.name} failed; plan made without it."
            error = str(exc) if isinstance(exc, ToolMockFailure) else f"{type(exc).__name__}: {exc}"
            return ToolOutcome(
                ok=False,
                tool=name,
                error=error[:400],
                summary=f"{tool.label or name} unavailable",
                limitations=[note],
                latency_ms=round(latency_ms, 1),
                args=validated,
                args_valid=True,
            )

    async def _invoke(
        self,
        tool: BaseTool,
        args: Any,
        validated: dict[str, Any],
        ctx: ToolContext,
        mocks: dict[str, Any],
    ) -> RawToolResult:
        mock = mocks.get(tool.name) if mocks else None
        if mock is not None:
            if callable(mock):
                mock = mock(validated)
            if not isinstance(mock, dict):
                raise ToolMockFailure("mock returned a non-dict value")
            if mock.get("timeout"):
                raise asyncio.TimeoutError()
            if not mock.get("ok", True):
                raise ToolMockFailure(str(mock.get("error") or f"{tool.name} mock failure"))
            data = mock.get("data", {})
            summary = mock.get("summary") or self._safe_summary(tool, validated, data)
            return RawToolResult(
                data=data,
                summary=summary,
                limitations=list(mock.get("limitations") or []),
                untrusted=bool(mock.get("untrusted", tool.name == "search_travel_web")),
                llm_content=mock.get("llm_content") or compact_json(data, self.settings.max_tool_outputs_chars),
                injection_flags=list(mock.get("injection_flags") or []),
            )
        return await tool._run(args, ctx)

    @staticmethod
    def _safe_summary(tool: BaseTool, args: dict[str, Any], data: Any) -> str:
        try:
            return tool.summarize(args, data)
        except Exception:
            return f"{tool.label or tool.name}: done"


def observation_from_outcome(outcome: ToolOutcome, obs_id: str, started_at: datetime | None = None) -> Observation:
    args = outcome.args or {}
    return Observation(
        id=obs_id,
        tool=outcome.tool,
        args=args,
        ok=outcome.ok,
        data=outcome.data,
        error=outcome.error,
        latency_ms=outcome.latency_ms,
        started_at=started_at or utcnow(),
        untrusted=outcome.untrusted,
        summary=outcome.summary,
        limitations=list(outcome.limitations),
        llm_content=outcome.llm_content,
        injection_flags=list(outcome.injection_flags),
    )
