"""Seed the SQLite + Chroma memory stores from data/seed/personas.json.

Usage (from backend/):
    python scripts/seed_memory.py --reset --verify
    python -m app.memory.ingest --reset --verify
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import delete

from app.config import Settings, get_settings
from app.db.models import MemoryRow
from app.db.session import session_scope
from app.memory.retrieval import MemoryRetriever
from app.memory.store import TravelMemoryStore
from app.schemas.memory import MemoryDoc, MemoryType
from app.schemas.profile import UserProfile


class PersonaSeed(BaseModel):
    key: str
    profile: dict[str, Any]
    memories: list[MemoryDoc] = Field(default_factory=list)


class SeedFile(BaseModel):
    version: int = 1
    personas: list[PersonaSeed]


def load_seed(path: Path | None = None, settings: Settings | None = None) -> SeedFile:
    settings = settings or get_settings()
    seed_path = Path(path or settings.seed_file)
    with open(seed_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    # Memories inherit their persona as user_id when the seed file omits it.
    for persona in raw.get("personas", []):
        for mem in persona.get("memories", []):
            mem.setdefault("user_id", persona.get("key"))
    seed = SeedFile.model_validate(raw)
    return seed


def seed_database(
    *,
    reset: bool = False,
    settings: Settings | None = None,
    store: TravelMemoryStore | None = None,
    retriever: MemoryRetriever | None = None,
    seed_path: Path | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    settings.ensure_dirs()
    store = store or TravelMemoryStore(settings)
    retriever = retriever or MemoryRetriever(store, settings)
    seed = load_seed(seed_path, settings)

    if reset:
        store.reset_collection()
        keys = [p.key for p in seed.personas]
        with session_scope(settings.db_url) as session:
            session.execute(delete(MemoryRow).where(MemoryRow.user_id.in_(keys)))

    started = time.perf_counter()
    summary: dict[str, Any] = {"users": [], "memories": 0, "chunks": 0, "reset": reset}
    for persona in seed.personas:
        profile_raw = dict(persona.profile)
        profile_raw["user_id"] = persona.key
        profile = UserProfile.model_validate(profile_raw)
        store.ensure_user(
            persona.key,
            display_name=profile.display_name,
            persona_key=persona.key,
            profile=profile,
        )
        count = 0
        for mem in persona.memories:
            if mem.user_id != persona.key:
                mem = mem.model_copy(update={"user_id": persona.key})
            store.upsert_memory(mem)
            count += 1
        summary["users"].append({"user_id": persona.key, "memories": count})
        summary["memories"] += count
        summary["chunks"] += store.chroma_count(persona.key)

    summary["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    summary["collection_size"] = int(store.collection.count())
    return summary


DEFAULT_VERIFY_QUERIES: list[tuple[str, str, dict[str, Any] | None, str]] = [
    ("aarav", "What do I always pack for cold weather?", {"doc_type": "packing_list", "filters": {"season": "winter"}}, "cold-weather packing list"),
    ("aarav", "boutique cafe with good coffee in Udaipur", {"doc_type": "saved_place", "filters": {"city": "Udaipur"}}, "saved cafe"),
    ("aarav", "how much did my Udaipur trip cost per day?", None, "budget note / itinerary"),
    ("meera", "What should I pack for a monsoon workation?", {"filters": {"trip_type": "workation"}}, "workation packing list"),
    ("kabir", "cheap hostel with mountain view", {"doc_type": "saved_place", "filters": {"category": "stay"}}, "saved hostel"),
    ("kabir", "what did I regret about my treks and trips?", {"doc_type": "reflection"}, "reflections"),
]


def verify_seed(retriever: MemoryRetriever, *, verbose: bool = True) -> list[dict[str, Any]]:
    """Run example queries and return what was retrieved (also printed)."""
    results: list[dict[str, Any]] = []
    for user_id, query, kwargs, label in DEFAULT_VERIFY_QUERIES:
        kwargs = kwargs or {}
        hits = retriever.retrieve(user_id, query, top_k=4, **kwargs)
        results.append(
            {
                "user_id": user_id,
                "label": label,
                "query": query,
                "hits": [h.model_dump(mode="json") for h in hits],
            }
        )
        if verbose:
            print(f"\n[{user_id}] {label}: \"{query}\"")
            for h in hits:
                print(
                    f"   #{h.rank} {h.memory_id} [{h.doc_type.value}] sim={h.similarity:.3f} "
                    f"recency={h.recency:.3f} score={h.score:.3f} | {h.text.splitlines()[1][:90] if len(h.text.splitlines()) > 1 else h.text[:90]}"
                )
            if not hits:
                print("   (no hits)")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed TasteTrip travel memory (SQLite + ChromaDB).")
    parser.add_argument("--reset", action="store_true", help="Drop the Chroma collection and re-embed everything.")
    parser.add_argument("--verify", action="store_true", help="Run example retrieval queries afterwards.")
    parser.add_argument("--user", default=None, help="Only verify queries for this persona.")
    parser.add_argument("--json", action="store_true", help="Print the summary as JSON.")
    args = parser.parse_args(argv)

    settings = get_settings()
    store = TravelMemoryStore(settings)
    retriever = MemoryRetriever(store, settings)
    summary = seed_database(reset=args.reset, settings=settings, store=store, retriever=retriever)

    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(f"Seeded {len(summary['users'])} personas, {summary['memories']} memories, {summary['chunks']} chunks "
              f"(collection size {summary['collection_size']}) in {summary['latency_ms']} ms")
        for u in summary["users"]:
            print(f"  - {u['user_id']}: {u['memories']} memories")
    if args.verify:
        if args.user:
            global DEFAULT_VERIFY_QUERIES
            DEFAULT_VERIFY_QUERIES = [q for q in DEFAULT_VERIFY_QUERIES if q[0] == args.user]
        verify_seed(retriever)
    return 0


if __name__ == "__main__":
    sys.exit(main())
