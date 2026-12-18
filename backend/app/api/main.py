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

    # ---------------------------------------------------------------- chat
    async def _execute_chat(
        body: ChatRequest,
        sink: Callable[[dict[str, Any]], None],
    ) -> AgentResult:
        user_id = _uid(body.user_id)
        prompt = (body.prompt or "").strip()
        if not prompt:
            raise ValueError("prompt must not be empty")
        runner, owns = await get_runner(body.model)
        try:
            return await runner.run(prompt, user_id, today=body.today, event_sink=sink)
        finally:
            if owns:
                await runner.aclose()

    @app.post("/chat")
    async def chat(body: ChatRequest, request: Request):
        accepts = (request.headers.get("accept") or "").lower()
        wants_stream = body.stream is True or ("text/event-stream" in accepts and body.stream is not False)

        if not wants_stream:
            try:
                result = await _execute_chat(body, lambda event: None)
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
            except Exception as exc:  # never leak a raw 500 for an agent failure
                raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
            try:
                recorder.record(result)
            except Exception:
                pass
            return result.model_dump(mode="json")

        async def event_stream() -> AsyncIterator[str]:
            queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

            def sink(event: dict[str, Any]) -> None:
                if event.get("type") == "final":
                    try:
                        recorder.record(event["result"])
                    except Exception:
                        pass
                queue.put_nowait(event)

            task = asyncio.create_task(_execute_chat(body, sink))
            final_seen = False
            try:
                while True:
                    if task.done() and queue.empty():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=0.2)
                    except asyncio.TimeoutError:
                        continue
                    yield _sse(event)
                    if event.get("type") == "final":
                        final_seen = True
                        break
                if final_seen:
                    await task
                else:
                    exc = task.exception() if task.done() and not task.cancelled() else None
                    message = f"{type(exc).__name__}: {exc}" if exc else "The agent run ended without a result."
                    yield _sse({"type": "error", "error": message})
                    if not task.done():
                        task.cancel()
            except asyncio.CancelledError:
                task.cancel()
                raise
            finally:
                if not task.done():
                    task.cancel()
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ------------------------------------------------------------- profile
    @app.get("/profile")
    async def get_profile(user_id: str | None = Query(default=None)) -> dict[str, Any]:
        store = await get_store()
        profile = store.get_profile(_uid(user_id))
        if profile is None:
            raise HTTPException(status_code=404, detail=f"No profile for user '{_uid(user_id)}'.")
        return profile.model_dump(mode="json")

    @app.put("/profile")
    async def put_profile(body: UserProfile, user_id: str | None = Query(default=None)) -> dict[str, Any]:
        store = await get_store()
        uid = _uid(user_id or body.user_id)
        profile = body.model_copy(update={"user_id": uid})
        saved = store.save_profile(profile)
        return saved.model_dump(mode="json")

    @app.get("/users")
    async def list_users() -> list[dict[str, Any]]:
        store = await get_store()
        return store.list_users()

    # ------------------------------------------------------------ memories
    @app.get("/memories")
    async def list_memories(
        user_id: str | None = Query(default=None),
        doc_type: str | None = Query(default=None),
        q: str | None = Query(default=None),
        include_inactive: bool = Query(default=True),
    ) -> list[dict[str, Any]]:
        store = await get_store()
        uid = _uid(user_id)
        wanted_type: str | None = None
        if doc_type and doc_type != "all":
            try:
                wanted_type = MemoryType(doc_type).value
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=f"Invalid doc_type '{doc_type}'.") from exc
        memories = store.list_memories(uid, include_inactive=include_inactive)
        if wanted_type:
            memories = [m for m in memories if m.doc_type.value == wanted_type]
        if q and q.strip():
            terms = [t for t in q.lower().split() if t]
            def haystack(m) -> str:
                return f"{m.title} {m.text} {json.dumps(m.metadata, ensure_ascii=False)}".lower()
            memories = [m for m in memories if any(t in haystack(m) for t in terms)]
        return [m.to_public() for m in memories]

    @app.post("/memories", status_code=status.HTTP_201_CREATED)
    async def create_memory(body: MemoryCreate, user_id: str | None = Query(default=None)) -> dict[str, Any]:
        store = await get_store()
        uid = _uid(user_id)
        store.ensure_user(uid)
        memory = store.add_memory(body, uid)
        return memory.to_public()

    @app.put("/memories/{memory_id}")
    async def update_memory(
        memory_id: str,
        body: MemoryUpdate,
        user_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        store = await get_store()
        existing = store.get_memory(memory_id)
        if existing is None or (user_id and existing.user_id != user_id):
            raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
        try:
            updated = store.update_memory(memory_id, body)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:  # validation of edited metadata
            raise HTTPException(status_code=422, detail=f"{type(exc).__name__}: {exc}") from exc
        return updated.to_public()

    @app.delete("/memories/{memory_id}")
    async def delete_memory(memory_id: str, user_id: str | None = Query(default=None)) -> dict[str, Any]:
        store = await get_store()
        existing = store.get_memory(memory_id)
        if existing is None or (user_id and existing.user_id != user_id):
            raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
        deleted = store.delete_memory(memory_id)
        return {"deleted": bool(deleted), "memory_id": memory_id}

    @app.get("/export")
    async def export_user(user_id: str | None = Query(default=None)) -> dict[str, Any]:
        store = await get_store()
        uid = _uid(user_id)
        data = store.export_user(uid)
        if data.get("profile") is None:
            raise HTTPException(status_code=404, detail=f"No profile for user '{uid}'.")
        return data

    @app.delete("/delete-all")
    async def delete_all(user_id: str | None = Query(default=None)) -> dict[str, Any]:
        store = await get_store()
        uid = _uid(user_id)
        deleted = store.delete_all(uid)
        blank = make_blank_profile(uid)
        saved = store.save_profile(blank)
        traces_deleted = recorder.delete_user(uid)
        return {
            "user_id": uid,
            "deleted_memories": int(deleted),
            "deleted_traces": int(traces_deleted),
            "profile": saved.model_dump(mode="json"),
        }

    # -------------------------------------------------------------- traces
    @app.get("/traces")
    async def list_traces(
        user_id: str | None = Query(default=None),
        status_filter: str | None = Query(default=None, alias="status"),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        return recorder.list(user_id=user_id, status=status_filter, limit=limit)

    @app.get("/traces/{run_id}")
    async def get_trace(run_id: str) -> dict[str, Any]:
        record = recorder.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Trace '{run_id}' not found.")
        return record

    @app.delete("/traces/{run_id}")
    async def delete_trace(run_id: str) -> dict[str, Any]:
        deleted = recorder.delete(run_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Trace '{run_id}' not found.")
        return {"deleted": True, "run_id": run_id}

    # ----------------------------------------------------------- memory debug
    @app.get("/memories/retrieve")
    async def retrieve_memories(
        q: str = Query(min_length=1),
        user_id: str | None = Query(default=None),
        top_k: int = Query(default=4, ge=1, le=6),
    ) -> dict[str, Any]:
        runner, _ = await get_runner()
        uid = _uid(user_id)
        hits = runner.toolkit.retriever.retrieve(uid, q, top_k=top_k)
        resolved, conflicts = resolve_memory_conflicts(hits, profile=runner.toolkit.store.get_profile(uid), max_items=top_k)
        return {
            "query": q,
            "results": [h.model_dump(mode="json") for h in resolved],
            "conflicts": [c.model_dump(mode="json") for c in conflicts],
        }

    return app


app = create_app()
