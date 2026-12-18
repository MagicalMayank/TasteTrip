"""Phase 5: FastAPI server + trace recorder contract tests (offline)."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.agent.runner import AgentRunner
from app.api.main import create_app
from app.tools.registry import AgentToolkit

from conftest import (
    EXAMPLE_PROMPT,
    NOW,
    STANDARD_MOCKS,
    TODAY,
    ScriptedAdapter,
    planner_script,
    sample_draft,
)


def _client(settings, seeded_store, retriever, responses, tmp_path, **kwargs):
    adapter = ScriptedAdapter(responses)
    toolkit = AgentToolkit(settings, store=seeded_store, retriever=retriever)
    runner = AgentRunner(settings, adapter=adapter, toolkit=toolkit)

    def factory():
        return runner

    app = create_app(settings, runner_factory=factory, **kwargs)
    return TestClient(app), adapter


def test_health_profile_and_memory_crud(settings, seeded_store, retriever, tmp_path):
    from app.trace_store import TraceRecorder

    client, _ = _client(settings, seeded_store, retriever, [], tmp_path, recorder=TraceRecorder(settings, tmp_path / "traces"))
    with client:
        r = client.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"

        r = client.get("/profile", params={"user_id": "aarav"})
        assert r.status_code == 200 and r.json()["home_city"] == "Delhi"

        # update profile for a throwaway user
        profile = {
            "user_id": "apitest", "display_name": "API Tester", "home_city": "Pune", "currency": "INR",
            "daily_budget": 5000, "pace": "balanced", "stay_style": "boutique",
            "food_preferences": ["coffee"], "dietary_restrictions": [], "dislikes": [],
            "luggage_style": "carry-on", "preferred_months": [12], "onboarded": True,
        }
        r = client.put("/profile", params={"user_id": "apitest"}, json=profile)
        assert r.status_code == 200 and r.json()["home_city"] == "Pune"
        assert client.get("/profile", params={"user_id": "apitest"}).json()["display_name"] == "API Tester"

        # create -> list -> update -> delete memory
        payload = {
            "doc_type": "saved_place", "title": "Test Cafe", "text": "Quiet filter coffee spot.",
            "metadata": {"city": "Pune", "category": "cafe"}, "source": "manual",
        }
        r = client.post("/memories", params={"user_id": "apitest"}, json=payload)
        assert r.status_code == 201, r.text
        mem = r.json()
        mid = mem["memory_id"]
        assert mem["title"] == "Test Cafe" and mem["metadata"]["city"] == "Pune"

        r = client.get("/memories", params={"user_id": "apitest", "doc_type": "saved_place", "q": "filter coffee"})
        assert r.status_code == 200 and [m["memory_id"] for m in r.json()] == [mid]
        assert client.get("/memories", params={"user_id": "apitest", "q": "no-such-term"}).json() == []

        r = client.put(f"/memories/{mid}", params={"user_id": "apitest"}, json={"title": "Test Cafe Edited", "active": False})
        assert r.status_code == 200 and r.json()["title"] == "Test Cafe Edited" and r.json()["active"] is False
        # inactive by default still visible in vault listing
        assert any(m["memory_id"] == mid for m in client.get("/memories", params={"user_id": "apitest"}).json())
        assert client.get("/memories", params={"user_id": "apitest", "include_inactive": False}).json() == []

        r = client.delete(f"/memories/{mid}", params={"user_id": "apitest"})
        assert r.status_code == 200 and r.json()["deleted"] is True
        assert client.get("/memories", params={"user_id": "apitest"}).json() == []

        # export + delete-all
        client.post("/memories", params={"user_id": "apitest"}, json=payload)
        exp = client.get("/export", params={"user_id": "apitest"})
        assert exp.status_code == 200
        body = exp.json()
        assert body["profile"]["home_city"] == "Pune" and len(body["memories"]) == 1 and "exported_at" in body

        gone = client.delete("/delete-all", params={"user_id": "apitest"})
        assert gone.status_code == 200 and gone.json()["deleted_memories"] == 1
        assert gone.json()["profile"]["home_city"] is None
        assert client.get("/memories", params={"user_id": "apitest"}).json() == []

        # missing resources
        assert client.get("/profile", params={"user_id": "nobody-here"}).status_code == 404
        assert client.delete("/memories/does-not-exist", params={"user_id": "apitest"}).status_code == 404


def test_chat_json_records_trace_and_returns_verifier(settings, seeded_store, retriever, tmp_path):
    from app.trace_store import TraceRecorder

    recorder = TraceRecorder(settings, tmp_path / "traces")
    client, adapter = _client(
        settings, seeded_store, retriever,
        planner_script() + [json.dumps(sample_draft())],
        tmp_path, recorder=recorder,
    )
    with client:
        # inject mocks? The real HTTP layer has no mocks: patch runner.toolkit execute via adapter is not enough.
        # Use the scripted tools by monkeypatching the toolkit's execute for weather/distance? Instead the
        # tool_calls would hit the network. Patch the toolkit execute to use offline mocks.
        runner = client.app.state.runner_factory()
        original_execute = runner.toolkit.execute

        async def fake_execute(name, raw_args, *, user_id, now=None, mocks=None):
            return await original_execute(name, raw_args, user_id=user_id, now=NOW, mocks=STANDARD_MOCKS)

        runner.toolkit.execute = fake_execute  # type: ignore[method-assign]

        r = client.post("/chat", json={"prompt": EXAMPLE_PROMPT, "user_id": "aarav", "today": TODAY.isoformat()})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "ok", body.get("error")
        assert body["itinerary"]["days"] and len(body["itinerary"]["days"]) == 4
        assert body["verification"]["passed"] is True
        assert body["verification"]["verified"] == body["verification"]["total"]
        run_id = body["trace"]["run_id"]

        # trace recorder persisted the run and exposes list + detail endpoints
        listed = client.get("/traces", params={"user_id": "aarav"}).json()
        assert any(item["run_id"] == run_id for item in listed)
        detail = client.get(f"/traces/{run_id}")
        assert detail.status_code == 200 and detail.json()["result"]["status"] == "ok"
        assert client.get("/traces/no-such-run").status_code == 404


def test_chat_sse_stream_emits_run_events(settings, seeded_store, retriever, tmp_path):
    from app.trace_store import TraceRecorder

    recorder = TraceRecorder(settings, tmp_path / "traces")
    client, adapter = _client(
        settings, seeded_store, retriever,
        planner_script() + [json.dumps(sample_draft())],
        tmp_path, recorder=recorder,
    )
    with client:
        runner = client.app.state.runner_factory()
        original_execute = runner.toolkit.execute

        async def fake_execute(name, raw_args, *, user_id, now=None, mocks=None):
            return await original_execute(name, raw_args, user_id=user_id, now=NOW, mocks=STANDARD_MOCKS)

        runner.toolkit.execute = fake_execute  # type: ignore[method-assign]

        r = client.post(
            "/chat",
            json={"prompt": EXAMPLE_PROMPT, "user_id": "aarav", "today": TODAY.isoformat(), "stream": True},
            headers={"Accept": "text/event-stream"},
        )
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = []
        for chunk in r.text.split("\n\n"):
            if chunk.startswith("data:"):
                payload = chunk[len("data:"):].strip()
                if payload and payload != "[DONE]":
                    events.append(json.loads(payload))
        types = [e["type"] for e in events]
        assert types[0] == "run_start"
        assert "step" in types and "tool_result" in types
        assert types[-1] == "final"
        assert events[-1]["result"]["status"] == "ok"
        assert recorder.list(user_id="aarav")


def test_chat_rejects_empty_prompt(settings, seeded_store, retriever, tmp_path):
    client, _ = _client(settings, seeded_store, retriever, [], tmp_path)
    with client:
        assert client.post("/chat", json={"prompt": "", "user_id": "aarav"}).status_code == 422
