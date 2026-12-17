"""Phase 1: SQLite is the source of truth, Chroma mirrors it, every mutation is immediate."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.memory import MemoryCreate, MemoryDoc, MemoryType, MemoryUpdate
from app.schemas.profile import UserProfile, make_blank_profile

from conftest import NOW


def _reflection(text: str, *, date: str = "2026-03-01", destination: str = "Jaipur", sentiment: str = "positive", title: str = "Jaipur reflection") -> MemoryCreate:
    return MemoryCreate(
        doc_type=MemoryType.reflection,
        title=title,
        text=text,
        date=date,
        metadata={"destination": destination, "sentiment": sentiment},
    )


def test_add_memory_is_stored_in_sqlite_chroma_and_retrievable(fresh):
    store, ret, s = fresh
    m = store.add_memory(_reflection("Loved the quiet morning at Nahargarh and the filter coffee in the old city."), "u1")
    assert m.memory_id.startswith("mem_")
    assert m.metadata["date"] == "2026-03-01"  # auto-filled from the doc date

    listed = store.list_memories("u1")
    assert [x.memory_id for x in listed] == [m.memory_id]
    assert listed[0].text == m.text
    assert store.chroma_memory_ids("u1") == {m.memory_id}
    assert store.chroma_count("u1") == 1

    hits = ret.retrieve("u1", "quiet morning Nahargarh filter coffee", now=NOW)
    assert [h.memory_id for h in hits] == [m.memory_id]
    assert hits[0].doc_type == MemoryType.reflection


def test_edit_memory_updates_both_stores_without_stale_chunks(fresh):
    store, ret, s = fresh
    m = store.add_memory(_reflection("Loved the noisy tourist market and the crowded fort."), "u1")
    old_text = m.text

    updated = store.update_memory(
        m.memory_id,
        MemoryUpdate(title="Jaipur, edited", text="Loved the silent stepwell at dawn; skipped the crowded fort.", metadata={"destination": "Jaipur", "sentiment": "mixed"}),
    )
    assert updated.title == "Jaipur, edited"
    assert updated.metadata["sentiment"] == "mixed"

    row = store.get_memory(m.memory_id)
    assert row is not None and row.title == "Jaipur, edited" and row.text == updated.text
    # Chroma was fully re-written for this memory: same single chunk, new document text, no stale chunk ids.
    got = store.collection.get(where={"memory_id": m.memory_id}, include=["documents", "metadatas"])
    assert len(got["ids"]) == 1
    assert "Jaipur, edited" in got["documents"][0]  # chunk = header (new title) + new text
    assert "Loved the silent stepwell at dawn" in got["documents"][0]
    assert old_text not in got["documents"][0]
    assert json_meta(got["metadatas"][0])["sentiment"] == "mixed"
    assert store.chroma_memory_ids("u1") == {m.memory_id}
    all_docs = store.collection.get(where={"user_id": "u1"}, include=["documents"])["documents"]
    assert all_docs and all(old_text not in d for d in all_docs)

    hits = ret.retrieve("u1", "silent stepwell at dawn", now=NOW)
    assert hits and updated.text in hits[0].text  # chunk = header + text


def json_meta(md) -> dict:
    import json

    return json.loads(md["meta_json"])


def test_changing_rank_metadata_after_edit_affects_filtered_retrieval(fresh):
    store, ret, s = fresh
    m = store.add_memory(_reflection("Loved the fort at opening time.", destination="Jaipur", sentiment="positive"), "u1")
    assert ret.retrieve("u1", "fort at opening time", filters={"sentiment": "positive"}, now=NOW)
    store.update_memory(m.memory_id, MemoryUpdate(metadata={"destination": "Jaipur", "sentiment": "negative"}))
    assert ret.retrieve("u1", "fort at opening time", filters={"sentiment": "positive"}, now=NOW) == []
    hits = ret.retrieve("u1", "fort at opening time", filters={"sentiment": "negative"}, now=NOW)
    assert [h.memory_id for h in hits] == [m.memory_id]


def test_toggle_off_and_on_is_immediate_in_both_stores(fresh):
    store, ret, s = fresh
    m = store.add_memory(_reflection("Regretted the packed day and the 6am flight."), "u1")

    off = store.set_active(m.memory_id, False)
    assert off.active is False
    assert store.get_memory(m.memory_id).active is False
    md = store.collection.get(where={"memory_id": m.memory_id}, include=["metadatas"])["metadatas"][0]
    assert md["active"] is False
    assert ret.retrieve("u1", "regretted packed day 6am flight", now=NOW) == []
    assert store.list_memories("u1", include_inactive=False) == []
    assert len(store.list_memories("u1", include_inactive=True)) == 1

    on = store.set_active(m.memory_id, True)
    assert on.active is True
    assert [h.memory_id for h in ret.retrieve("u1", "regretted packed day 6am flight", now=NOW)] == [m.memory_id]


def test_toggle_via_update_payload(fresh):
    store, ret, s = fresh
    m = store.add_memory(_reflection("Skipped the early flight and took the afternoon train."), "u1")
    store.update_memory(m.memory_id, MemoryUpdate(active=False))
    assert ret.retrieve("u1", "afternoon train", now=NOW) == []
    store.update_memory(m.memory_id, MemoryUpdate(active=True))
    assert len(ret.retrieve("u1", "afternoon train", now=NOW)) == 1


def test_delete_memory_removes_it_everywhere(fresh):
    store, ret, s = fresh
    keep = store.add_memory(_reflection("Loved the rooftop dinner.", destination="Jaipur"), "u1")
    gone = store.add_memory(_reflection("Loved the elephant sanctuary visit.", destination="Jaipur"), "u1")
    assert len(store.chroma_memory_ids("u1")) == 2

    assert store.delete_memory(gone.memory_id) is True
    assert store.delete_memory(gone.memory_id) is False  # idempotent
    assert store.get_memory(gone.memory_id) is None
    assert store.chroma_memory_ids("u1") == {keep.memory_id}
    ids = [h.memory_id for h in ret.retrieve("u1", "elephant sanctuary visit", now=NOW)]
    assert gone.memory_id not in ids
    assert [m.memory_id for m in store.list_memories("u1")] == [keep.memory_id]


def test_delete_all_only_affects_one_user(fresh):
    store, ret, s = fresh
    store.ensure_user("u1")
    store.ensure_user("u2")
    store.add_memory(_reflection("Udaipur was slow and lovely."), "u1")
    store.add_memory(_reflection("Udaipur was slow and lovely."), "u1")
    keep = store.add_memory(_reflection("Udaipur was slow and lovely."), "u2")

    assert store.delete_all("u1") == 2
    assert store.list_memories("u1") == []
    assert store.chroma_count("u1") == 0
    assert ret.retrieve("u1", "slow and lovely Udaipur", now=NOW) == []
    # u2 untouched
    assert [m.memory_id for m in store.list_memories("u2")] == [keep.memory_id]
    assert store.chroma_memory_ids("u2") == {keep.memory_id}
    assert store.get_profile("u1") is not None  # profile kept; only memories deleted


def test_export_and_profile_crud(fresh):
    store, ret, s = fresh
    profile = UserProfile(
        user_id="u1", display_name="Test Traveler", home_city="Pune", currency="INR", daily_budget=3000,
        pace="relaxed", stay_style="homestay", dislikes=["Early flights", "crowds"], dietary_restrictions=["Vegetarian"],
        luggage_style="carry-on", onboarded=True,
    )
    store.save_profile(profile)
    loaded = store.get_profile("u1")
    assert loaded is not None
    assert loaded.home_city == "Pune" and loaded.daily_budget == 3000
    assert loaded.dislikes == ["early-flights", "crowds"]  # canonicalised on validation
    assert loaded.dietary_restrictions == ["vegetarian"]

    m = store.add_memory(_reflection("Loved the monsoon drive.", destination="Lonavala"), "u1")
    export = store.export_user("u1")
    assert export["user_id"] == "u1"
    assert export["profile"]["home_city"] == "Pune"
    assert [x["memory_id"] for x in export["memories"]] == [m.memory_id]
    assert "exported_at" in export


def test_delete_user_wipes_profile_memories_and_chroma(fresh):
    store, ret, s = fresh
    store.ensure_user("u1")
    store.add_memory(_reflection("Some memory text."), "u1")
    store.delete_user("u1")
    assert store.get_profile("u1") is None
    assert store.list_memories("u1") == []
    assert store.chroma_count("u1") == 0


def test_rebuild_chroma_from_sqlite(fresh):
    store, ret, s = fresh
    store.add_memory(_reflection("Loved the blue pottery workshop in Jaipur."), "u1")
    store.add_memory(_reflection("Loved the blue pottery workshop in Jaipur."), "u1")
    before = store.chroma_count("u1")
    assert before == 2
    # Simulate a lost/corrupted vector index: empty Chroma, then rebuild from SQLite.
    store.collection.delete(where={"user_id": "u1"})
    assert ret.retrieve("u1", "blue pottery workshop", now=NOW) == []
    rebuilt = store.rebuild_chroma()
    assert rebuilt == before
    hits = ret.retrieve("u1", "blue pottery workshop", now=NOW)
    assert len(hits) == 2


# ------------------------------------------------------------- validation
def test_memory_metadata_validation_per_doc_type(fresh):
    store, ret, s = fresh

    def doc(**kw):
        base = dict(memory_id="valid-id-1", user_id="u1", doc_type="past_itinerary", title="t", text="x", date="2025-01-01", metadata={})
        base.update(kw)
        return MemoryDoc(**base)

    with pytest.raises(ValidationError):
        doc()  # past_itinerary without required metadata
    with pytest.raises(ValidationError):
        doc(metadata={"destination": "Goa", "season": "winter", "budget_tier": "luxury", "pace": "relaxed", "rating": 4})
    with pytest.raises(ValidationError):
        doc(metadata={"destination": "Goa", "season": "winter", "budget_tier": "mid", "pace": "relaxed", "rating": 9})
    ok = doc(metadata={"destination": "Goa", "season": "winter", "budget_tier": "mid", "pace": "relaxed", "rating": 4})
    assert ok.metadata["date"] == "2025-01-01"

    with pytest.raises(ValidationError):
        doc(doc_type="saved_place", metadata={"city": "Goa", "category": "spaceship"})
    with pytest.raises(ValidationError):
        doc(doc_type="packing_list", metadata={"trip_type": "trek", "season": "winter", "duration_days": 0})
    with pytest.raises(ValidationError):
        doc(doc_type="budget_note", metadata={"destination": "Goa", "currency": "INR", "daily_avg": -1})
    with pytest.raises(ValidationError):
        doc(doc_type="reflection", metadata={"destination": "Goa", "sentiment": "amazing"})
    with pytest.raises(ValidationError):
        doc(memory_id="bad id!")

    with pytest.raises(ValidationError):
        store.add_memory(
            MemoryCreate(doc_type=MemoryType.saved_place, title="Bad", text="x", metadata={"city": "Goa", "category": "nope"}),
            "u1",
        )
    assert store.list_memories("u1") == []


def test_writes_are_isolated_per_user_id(fresh):
    store, ret, s = fresh
    store.add_memory(_reflection("u1 beach memory", destination="Goa"), "u1")
    store.add_memory(_reflection("u2 mountain memory", destination="Manali"), "u1x")
    assert {h.user_id for h in ret.retrieve("u1", "beach memory", now=NOW)} == {"u1"}
    assert {h.user_id for h in ret.retrieve("u1x", "mountain memory", now=NOW)} == {"u1x"}
