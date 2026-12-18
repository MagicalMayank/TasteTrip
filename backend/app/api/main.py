"""FastAPI server for TasteTrip (Phase 5).

Contract (matches ``frontend/src/lib/api.ts`` Live Mode):
    GET    /health
    POST   /chat                 JSON AgentResult or SSE stream (Accept: text/event-stream)
    GET    /profile?user_id=
    PUT    /profile?user_id=
    GET    /memories?user_id=&doc_type=&q=
    POST   /memories?user_id=
    PUT    /memories/{memory_id}?user_id=
    DELETE /memories/{memory_id}?user_id=
    GET    /export?user_id=
    DELETE /delete-all?user_id=
Trace recorder:
    GET    /traces?user_id=&status=&limit=
    GET    /traces/{run_id}
    DELETE /traces/{run_id}

Run locally (from ``backend/``):
    .venv\\Scripts\\python.exe -m uvicorn app.api.main:app --reload --port 8000
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import date
from typing import Any, AsyncIterator, Callable

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.agent.runner import AgentRunner
from app.config import Settings, get_settings
from app.memory.safety import resolve_memory_conflicts
from app.schemas.memory import MemoryCreate, MemoryType, MemoryUpdate
from app.schemas.profile import UserProfile, make_blank_profile
from app.schemas.trace import AgentResult
from app.trace_store import TraceRecorder


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    user_id: str | None = None
    today: date | None = None
    stream: bool | None = None
    model: str | None = None


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


def create_app(
    settings: Settings | None = None,
    *,
    runner_factory: Callable[[], Any] | None = None,
    recorder: TraceRecorder | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    recorder = recorder or TraceRecorder(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            runner = getattr(app.state, "runner", None)
            if runner is not None:
                try:
                    await runner.aclose()
                except Exception:
                    pass
                app.state.runner = None

    app = FastAPI(
        title="TasteTrip API",
        description="Personal travel memory + grounded LangGraph planner",
        version="0.3.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.recorder = recorder
    app.state.runner = None
    app.state.runner_lock = asyncio.Lock()
    app.state.runner_factory = runner_factory or (lambda: AgentRunner(settings))
    app.state.rate_buckets = defaultdict(deque)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins or ["*"]),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -------------------------------------------------------- rate limiter
    @app.middleware("http")
    async def rate_limit(request: Request, call_next):
        limit = int(settings.rate_limit_per_minute or 0)
        if limit > 0 and request.url.path.startswith("/chat"):
            client = request.client.host if request.client else "local"
            bucket: deque[float] = app.state.rate_buckets[client]
            now = time.monotonic()
            while bucket and now - bucket[0] > 60.0:
                bucket.popleft()
            if len(bucket) >= limit:
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": f"Rate limit exceeded: {limit} chat requests per minute."},
                    headers={"Retry-After": "60"},
                )
            bucket.append(now)
        return await call_next(request)

    # ----------------------------------------------------------- helpers
    async def get_runner(model: str | None = None) -> tuple[AgentRunner, bool]:
        """Return (runner, owns_runner). Shared runner is created lazily."""
        if model:
            return AgentRunner(settings, model=model), True
        if app.state.runner is None:
            async with app.state.runner_lock:
                if app.state.runner is None:
                    created = app.state.runner_factory()
                    if asyncio.iscoroutine(created):
                        created = await created
                    app.state.runner = created
        return app.state.runner, False

    async def get_store():
        runner, _ = await get_runner()
        return runner.toolkit.store

    def _uid(value: str | None) -> str:
        return (value or settings.default_user).strip() or settings.default_user

    # -------------------------------------------------------------- health
    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "tastetrip",
            "version": "0.3.0",
            "mode": "live",
            "model": settings.model,
            "max_steps": settings.max_steps,
            "rate_limit_per_minute": settings.rate_limit_per_minute,
        }

    return app


app = create_app()
