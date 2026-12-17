"""Phase 1: RAG retrieval over the seeded travel memories (offline, real embeddings)."""
from __future__ import annotations

import pytest

from app.memory.retrieval import MemoryRetriever
from app.memory.store import TravelMemoryStore
from app.schemas.memory import MemoryCreate, MemoryType

from conftest import NOW


# ------------------------------------------------------------------ seeded
def test_seed_has_three_personas_and_24_memories(seeded_store: TravelMemoryStore):
    users = {u["id"]: u for u in seeded_store.list_users()}
    assert {"aarav", "meera", "kabir"} <= set(users)
    for uid in ("aarav", "meera", "kabir"):
        memories = seeded_store.list_memories(uid)
        assert len(memories) == 8, uid
        assert {m.doc_type for m in memories} == set(MemoryType)
        # every persona's memories are mirrored into Chroma as >= 1 chunk each
        assert seeded_store.chroma_count(uid) >= 8
        assert seeded_store.chroma_memory_ids(uid) == {m.memory_id for m in memories}


def test_aarav_profile_loaded_from_seed(seeded_store: TravelMemoryStore):
    p = seeded_store.get_profile("aarav")
    assert p is not None
    assert p.home_city == "Delhi"
    assert p.currency == "INR"
    assert p.daily_budget == 4500
    assert p.trip_budget_cap(4) == 18000
    assert p.has_dislike("early-flights") and p.has_dislike("crowds")


def test_cold_weather_packing_list_is_retrieved_complete(retriever: MemoryRetriever):
    hits = retriever.retrieve(
        "aarav",
        "What do I always pack for cold weather?",
        doc_type="packing_list",
        filters={"season": "winter"},
        top_k=4,
        now=NOW,
    )
    assert hits, "expected the cold-weather packing list"
    top = hits[0]
    assert top.memory_id == "aarav-pl-cold-trip"
    assert top.doc_type == MemoryType.packing_list
    assert top.rank == 1
    # The whole checklist (overview + warm layers + essentials), not just one category.
    assert "7 kg" in top.text
    assert "merino base layer" in top.text
    assert "Thermals" in top.text or "thermals" in top.text or "Warm layers" in top.text
    # metadata filter really filtered: no beach packing list
    assert all(h.metadata.get("season") == "winter" for h in hits)
    assert all(h.memory_id != "aarav-pl-beach-2024" for h in hits)


def test_metadata_filter_then_semantic_for_saved_cafe(retriever: MemoryRetriever):
    hits = retriever.retrieve(
        "aarav", "boutique cafe with good coffee in Udaipur", doc_type="saved_place",
        filters={"city": "Udaipur"}, top_k=4, now=NOW,
    )
    assert hits
    assert hits[0].memory_id == "aarav-sp-udaipur-edelweiss"
    assert all(h.doc_type == MemoryType.saved_place for h in hits)
    assert all(h.metadata["city"] == "Udaipur" for h in hits)


def test_budget_note_and_itinerary_surface_for_cost_question(retriever: MemoryRetriever):
    hits = retriever.retrieve("aarav", "how much did my Udaipur trip cost per day?", top_k=4, now=NOW)
    ids = [h.memory_id for h in hits]
    assert ids[0] in {"aarav-bn-udaipur", "aarav-it-udaipur-2024"}
    assert "aarav-bn-udaipur" in ids
    # scores are sorted descending and consistent with similarity × recency blend
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    for h in hits:
        expected = h.similarity * ((1 - retriever.settings.recency_weight) + retriever.settings.recency_weight * h.recency)
        assert h.score == pytest.approx(expected, abs=1e-3)
        assert 0.0 <= h.recency <= 1.0
        assert 0.0 <= h.similarity <= 1.0


def test_user_isolation(retriever: MemoryRetriever):
    for uid in ("aarav", "meera", "kabir"):
        hits = retriever.retrieve(uid, "packing list trip", top_k=6, now=NOW)
        assert hits
        assert all(h.user_id == uid for h in hits)


def test_workation_query_with_trip_type_filter(retriever: MemoryRetriever):
    hits = retriever.retrieve(
        "meera", "What should I pack for a monsoon workation?", filters={"trip_type": "workation"}, top_k=4, now=NOW,
    )
    assert hits[0].memory_id == "meera-pl-workation"
    assert all(h.metadata.get("trip_type") == "workation" for h in hits)


def test_kabir_hostel_and_reflections(retriever: MemoryRetriever):
    hostel = retriever.retrieve("kabir", "cheap hostel with mountain view", doc_type="saved_place", filters={"category": "stay"}, top_k=4, now=NOW)
    assert hostel and hostel[0].memory_id == "kabir-sp-manali-hostel"
    assert all(h.metadata.get("category") == "stay" for h in hostel)

    refl = retriever.retrieve("kabir", "what did I regret about my treks and trips?", doc_type="reflection", top_k=4, now=NOW)
    assert refl and all(h.doc_type == MemoryType.reflection for h in refl)
    assert all(h.metadata.get("sentiment") in {"positive", "mixed", "negative"} for h in refl)


def test_vibe_tags_list_filter_is_applied_post_query(retriever: MemoryRetriever):
    hits = retriever.retrieve(
        "aarav", "quiet place for coffee", doc_type="saved_place", filters={"vibe_tags": ["boutique"]}, top_k=4, now=NOW,
    )
    assert hits
    assert hits[0].memory_id == "aarav-sp-udaipur-edelweiss"
    assert all("boutique" in [t.lower() for t in h.metadata.get("vibe_tags", [])] for h in hits)
    none = retriever.retrieve("aarav", "quiet place for coffee", doc_type="saved_place", filters={"vibe_tags": ["does-not-exist"]}, top_k=4, now=NOW)
    assert none == []


def test_top_k_is_capped_at_six(retriever: MemoryRetriever):
    hits = retriever.retrieve("aarav", "trip packing food stay travel", top_k=50, now=NOW)
    assert 1 <= len(hits) <= 6
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_at_most_two_chunks_per_memory(retriever: MemoryRetriever):
    hits = retriever.retrieve("aarav", "Udaipur itinerary days cafes haveli lake", top_k=6, now=NOW)
    counts: dict[str, int] = {}
    for h in hits:
        counts[h.memory_id] = counts.get(h.memory_id, 0) + 1
    assert counts, "expected hits"
    assert max(counts.values()) <= retriever.settings.max_chunks_per_memory == 2
    assert len({h.chunk_id for h in hits}) == len(hits)


# ------------------------------------------------------------- fresh store
def _saved_place(mid: str, *, date: str, text: str, city: str = "Udaipur", title: str = "Saved place", tags: list[str] | None = None) -> MemoryCreate:
    return MemoryCreate(
        doc_type=MemoryType.saved_place,
        title=title,
        text=text,
        date=date,
        metadata={"city": city, "category": "cafe", "vibe_tags": tags or []},
    )


def test_recency_weighting_prefers_newer_memory_of_equal_relevance(fresh):
    store, ret, s = fresh
    old = store.add_memory(_saved_place("old-cafe", date="2020-01-10", text="Rooftop cafe with filter coffee and lake view.", title="Lake cafe"), "u1")
    new = store.add_memory(_saved_place("new-cafe", date="2026-11-20", text="Rooftop cafe with filter coffee and lake view.", title="Lake cafe"), "u1")
    hits = ret.retrieve("u1", "rooftop cafe filter coffee lake view", top_k=2, now=NOW, recency_weight=0.3)
    assert [h.memory_id for h in hits] == [new.memory_id, old.memory_id]
    assert hits[0].similarity == pytest.approx(hits[1].similarity, abs=1e-3)
    assert hits[0].recency > hits[1].recency
    assert hits[0].score > hits[1].score
    # with recency_weight = 0 relevance alone decides (identical text -> tie broken by date, newer first)
    zero = ret.retrieve("u1", "rooftop cafe filter coffee lake view", top_k=2, now=NOW, recency_weight=0.0)
    assert zero[0].score == pytest.approx(zero[1].score, abs=1e-3)


def test_inactive_memory_is_never_retrieved_and_toggle_is_immediate(fresh, seeded_store):
    store, ret, s = fresh
    m = store.add_memory(_saved_place("toggle-cafe", date="2026-01-05", text="Quiet bookshop cafe with pour-over coffee.", title="Bookshop cafe"), "u1")
    assert [h.memory_id for h in ret.retrieve("u1", "quiet bookshop pour-over coffee", now=NOW)] == [m.memory_id]

    store.set_active(m.memory_id, False)
    assert ret.retrieve("u1", "quiet bookshop pour-over coffee", now=NOW) == []
    # SQLite and Chroma agree on the flag; include_inactive still shows it for the memory manager.
    assert store.get_memory(m.memory_id).active is False
    shown = ret.retrieve("u1", "quiet bookshop pour-over coffee", include_inactive=True, now=NOW)
    assert [h.memory_id for h in shown] == [m.memory_id]

    store.set_active(m.memory_id, True)
    assert [h.memory_id for h in ret.retrieve("u1", "quiet bookshop pour-over coffee", now=NOW)] == [m.memory_id]

    # The same mechanism on the real seeded store: Aarav's Udaipur trip disappears while toggled off.
    r = MemoryRetriever(seeded_store, seeded_store.settings, embedder=seeded_store.embedder)

    def uids() -> set[str]:
        hits = r.retrieve("aarav", "Udaipur trip boutique cafe haveli lake", top_k=6, now=NOW)
        return {h.memory_id for h in hits}

    assert "aarav-it-udaipur-2024" in uids()
    try:
        seeded_store.set_active("aarav-it-udaipur-2024", False)
        assert "aarav-it-udaipur-2024" not in uids()
    finally:
        seeded_store.set_active("aarav-it-udaipur-2024", True)
    assert "aarav-it-udaipur-2024" in uids()


def test_empty_or_unknown_filter_returns_nothing(fresh):
    store, ret, s = fresh
    store.add_memory(_saved_place("cafe-1", date="2026-02-01", text="South Indian filter coffee and dosa.", city="Bengaluru"), "u1")
    assert ret.retrieve("u1", "filter coffee", filters={"city": "Udaipur"}, now=NOW) == []
    assert ret.retrieve("u2", "filter coffee", now=NOW) == []
    assert ret.retrieve("u1", "   ", now=NOW) == []


def test_chunking_multiday_itinerary_builds_overview_and_day_chunks(fresh):
    store, ret, s = fresh
    payload = MemoryCreate(
        doc_type=MemoryType.past_itinerary,
        title="Jaipur long weekend",
        text="Four slow days in Jaipur.",
        date="2025-02-10",
        metadata={"destination": "Jaipur", "season": "winter", "budget_tier": "mid", "pace": "relaxed", "rating": 4},
        days=[
            {"day": 1, "title": "Arrival and bazaar walk", "text": "Train in, checked into a haveli, evening bazaar walk."},
            {"day": 2, "title": "Forts at opening time", "text": "Amber Fort at 8am to beat crowds, quiet cafe lunch."},
        ],
    )
    m = store.add_memory(payload, "u1")
    got = store.collection.get(where={"memory_id": m.memory_id}, include=["documents", "metadatas"])
    assert len(got["ids"]) == 3  # overview + 2 days
    kinds = sorted(md["chunk_kind"] for md in got["metadatas"])
    assert kinds == ["day", "day", "overview"]
    hits = ret.retrieve("u1", "Amber Fort crowds opening time", top_k=3, now=NOW)
    assert hits and hits[0].memory_id == m.memory_id
    assert "Amber Fort at 8am" in hits[0].text
