"""TravelMemoryStore: SQLite is the source of truth, ChromaDB mirrors chunks.

Every mutation (add / edit / toggle / delete) updates SQLite and Chroma in the same
locked operation, so "don't use" toggles and deletions take effect immediately.
"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from app.config import Settings, get_settings
from app.db.models import MemoryRow, UserRow
from app.db.session import session_scope
from app.memory.chunking import ChunkDraft, chunk_memory
from app.memory.embeddings import Embedder, get_embedder
from app.schemas.memory import MemoryCreate, MemoryDoc, MemoryType, MemoryUpdate
from app.schemas.profile import UserProfile, make_blank_profile, utcnow

# Scalar metadata fields pushed down into Chroma `where` filters.
PUSHDOWN_FIELDS = (
    "doc_type",
    "destination",
    "city",
    "category",
    "season",
    "trip_type",
    "budget_tier",
    "pace",
    "currency",
    "sentiment",
)


def _as_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def row_to_memory(row: MemoryRow) -> MemoryDoc:
    extra = json.loads(row.extra_json or "{}")
    return MemoryDoc(
        memory_id=row.id,
        user_id=row.user_id,
        doc_type=row.doc_type,
        title=row.title,
        text=row.text,
        date=_as_utc(row.date),
        source=row.source,
        metadata=json.loads(row.metadata_json or "{}"),
        days=extra.get("days", []),
        groups=extra.get("groups", {}),
        active=bool(row.active),
    )


def chunk_id_for(memory_id: str, chunk_index: int) -> str:
    return f"{memory_id}::c{chunk_index}"


def build_chunk_metadata(memory: MemoryDoc, chunk: ChunkDraft) -> dict[str, Any]:
    """Chroma metadata must be flat scalars, so nested data goes into meta_json."""
    md: dict[str, Any] = {
        "memory_id": memory.memory_id,
        "user_id": memory.user_id,
        "doc_type": memory.doc_type.value,
        "title": memory.title[:200],
        "date_ts": float(memory.date.timestamp()),
        "source": memory.source[:120],
        "active": bool(memory.active),
        "chunk_index": int(chunk.chunk_index),
        "chunk_kind": chunk.chunk_kind,
        "meta_json": json.dumps(memory.metadata, ensure_ascii=False, sort_keys=True, default=str),
    }
    meta = memory.metadata
    for key in PUSHDOWN_FIELDS:
        if key == "doc_type":
            continue
        val = meta.get(key)
        if isinstance(val, str):
            md[key] = val
    for key in ("rating", "daily_avg"):
        if isinstance(meta.get(key), (int, float)) and not isinstance(meta.get(key), bool):
            md[key] = float(meta[key])
    if isinstance(meta.get("duration_days"), (int, float)):
        md["duration_days"] = int(meta["duration_days"])
    if meta.get("vibe_tags"):
        md["vibe_tags"] = ", ".join(str(t) for t in meta["vibe_tags"])
    return md


class TravelMemoryStore:
    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self.embedder = embedder or get_embedder(self.settings.embedding_model)
        self._client = None
        self._collection = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------- chroma
    @property
    def collection(self):
        with self._lock:
            if self._collection is None:
                import chromadb
                from chromadb.config import Settings as ChromaSettings

                self._client = chromadb.PersistentClient(
                    path=str(self.settings.chroma_dir),
                    settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
                )
                name = self.settings.chroma_collection
                try:
                    self._collection = self._client.get_or_create_collection(
                        name=name,
                        embedding_function=None,
                        configuration={"hnsw": {"space": "cosine"}},
                    )
                except TypeError:  # older chromadb
                    self._collection = self._client.get_or_create_collection(
                        name=name,
                        embedding_function=None,
                        metadata={"hnsw:space": "cosine"},
                    )
            return self._collection

    def reset_collection(self) -> None:
        """Drop and recreate the Chroma collection (used by seed --reset)."""
        with self._lock:
            self._collection = None
            if self._client is None:
                _ = self.collection
            self._client.delete_collection(self.settings.chroma_collection)
            self._collection = None
            _ = self.collection

    # ---------------------------------------------------------- embeddings
    def _embed_memory(self, memory: MemoryDoc) -> tuple[list[ChunkDraft], list[list[float]]]:
        chunks = chunk_memory(memory)
        vectors = self.embedder.encode([c.text for c in chunks])
        return chunks, vectors

    def _add_to_chroma(self, memory: MemoryDoc) -> int:
        chunks, vectors = self._embed_memory(memory)
        col = self.collection
        col.delete(where={"memory_id": memory.memory_id})
        col.add(
            ids=[chunk_id_for(memory.memory_id, c.chunk_index) for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[build_chunk_metadata(memory, c) for c in chunks],
            embeddings=vectors,
        )
        return len(chunks)

    # -------------------------------------------------------------- users
    def ensure_user(
        self,
        user_id: str,
        *,
        display_name: str | None = None,
        persona_key: str | None = None,
        profile: UserProfile | None = None,
    ) -> UserProfile:
        with self._lock, session_scope(self.settings.db_url) as session:
            row = session.get(UserRow, user_id)
            if row is None:
                prof = profile or make_blank_profile(user_id)
                prof.user_id = user_id
                if display_name:
                    prof.display_name = display_name
                row = UserRow(
                    id=user_id,
                    display_name=prof.display_name,
                    persona_key=persona_key,
                    profile_json=prof.model_dump_json(),
                )
                session.add(row)
                return prof
            if profile is not None:
                profile.user_id = user_id
                row.profile_json = profile.model_dump_json()
                row.display_name = profile.display_name
                if persona_key is not None:
                    row.persona_key = persona_key
                row.updated_at = utcnow()
                return profile
            return UserProfile.model_validate_json(row.profile_json)

    def save_profile(self, profile: UserProfile) -> UserProfile:
        profile.updated_at = utcnow()
        with self._lock, session_scope(self.settings.db_url) as session:
            row = session.get(UserRow, profile.user_id)
            if row is None:
                row = UserRow(
                    id=profile.user_id,
                    display_name=profile.display_name,
                    profile_json=profile.model_dump_json(),
                )
                session.add(row)
            else:
                row.profile_json = profile.model_dump_json()
                row.display_name = profile.display_name
                row.updated_at = utcnow()
        return profile

    def get_profile(self, user_id: str) -> UserProfile | None:
        with session_scope(self.settings.db_url) as session:
            row = session.get(UserRow, user_id)
            if row is None:
                return None
            return UserProfile.model_validate_json(row.profile_json)

    def list_users(self) -> list[dict[str, Any]]:
        with session_scope(self.settings.db_url) as session:
            rows = session.execute(select(UserRow).order_by(UserRow.id)).scalars().all()
            return [
                {"id": r.id, "display_name": r.display_name, "persona_key": r.persona_key}
                for r in rows
            ]

    def delete_user(self, user_id: str) -> None:
        with self._lock:
            self.collection.delete(where={"user_id": user_id})
            with session_scope(self.settings.db_url) as session:
                row = session.get(UserRow, user_id)
                if row is not None:
                    for mem in session.execute(select(MemoryRow).where(MemoryRow.user_id == user_id)).scalars().all():
                        session.delete(mem)
                    session.delete(row)

    # ----------------------------------------------------------- memories
    def upsert_memory(self, memory: MemoryDoc) -> MemoryDoc:
        """Insert or replace a memory in SQLite and re-embed it in Chroma."""
        with self._lock:
            with session_scope(self.settings.db_url) as session:
                if session.get(UserRow, memory.user_id) is None:
                    prof = make_blank_profile(memory.user_id)
                    prof.display_name = memory.user_id.replace("-", " ").title()
                    session.add(
                        UserRow(
                            id=memory.user_id,
                            display_name=prof.display_name,
                            profile_json=prof.model_dump_json(),
                        )
                    )
                    session.flush()  # user row must exist before the memory FK insert
                extra = json.dumps(
                    {"days": [d.model_dump() for d in memory.days], "groups": memory.groups},
                    ensure_ascii=False,
                )
                row = session.get(MemoryRow, memory.memory_id)
                now = utcnow()
                if row is None:
                    row = MemoryRow(id=memory.memory_id, created_at=now)
                    session.add(row)
                row.user_id = memory.user_id
                row.doc_type = memory.doc_type.value
                row.title = memory.title
                row.text = memory.text
                row.date = memory.date
                row.source = memory.source
                row.metadata_json = json.dumps(memory.metadata, ensure_ascii=False, sort_keys=True, default=str)
                row.extra_json = extra
                row.active = bool(memory.active)
                row.updated_at = now
                session.flush()
            self._add_to_chroma(memory)
            return memory

    def add_memory(self, payload: MemoryCreate, user_id: str) -> MemoryDoc:
        memory_id = f"mem_{uuid.uuid4().hex[:10]}"
        memory = MemoryDoc(
            memory_id=memory_id,
            user_id=user_id,
            doc_type=payload.doc_type,
            title=payload.title,
            text=payload.text,
            date=payload.date or utcnow(),
            source=payload.source or "manual",
            metadata=payload.metadata,
            days=payload.days,
            groups=payload.groups,
            active=True,
        )
        return self.upsert_memory(memory)

    def get_memory(self, memory_id: str) -> MemoryDoc | None:
        with session_scope(self.settings.db_url) as session:
            row = session.get(MemoryRow, memory_id)
            return row_to_memory(row) if row is not None else None

    def list_memories(self, user_id: str, include_inactive: bool = True) -> list[MemoryDoc]:
        with session_scope(self.settings.db_url) as session:
            stmt = select(MemoryRow).where(MemoryRow.user_id == user_id)
            if not include_inactive:
                stmt = stmt.where(MemoryRow.active.is_(True))
            rows = session.execute(stmt.order_by(MemoryRow.date.desc(), MemoryRow.id)).scalars().all()
            return [row_to_memory(r) for r in rows]

    def update_memory(self, memory_id: str, patch: MemoryUpdate) -> MemoryDoc:
        with self._lock:
            current = self.get_memory(memory_id)
            if current is None:
                raise KeyError(f"memory '{memory_id}' not found")
            data = current.model_dump()
            changes = patch.model_dump(exclude_unset=True, exclude_none=True)
            for key in ("title", "text", "date", "metadata", "days", "groups", "active"):
                if key in changes:
                    data[key] = changes[key]
            updated = MemoryDoc.model_validate(data)
            with session_scope(self.settings.db_url) as session:
                row = session.get(MemoryRow, memory_id)
                assert row is not None
                row.title = updated.title
                row.text = updated.text
                row.date = updated.date
                row.metadata_json = json.dumps(updated.metadata, ensure_ascii=False, sort_keys=True, default=str)
                row.extra_json = json.dumps(
                    {"days": [d.model_dump() for d in updated.days], "groups": updated.groups},
                    ensure_ascii=False,
                )
                row.active = bool(updated.active)
                row.updated_at = utcnow()
            self._add_to_chroma(updated)
            return updated

    def set_active(self, memory_id: str, active: bool) -> MemoryDoc:
        """Toggle "Don't use for planning" - SQLite + all Chroma chunks immediately."""
        with self._lock:
            with session_scope(self.settings.db_url) as session:
                row = session.get(MemoryRow, memory_id)
                if row is None:
                    raise KeyError(f"memory '{memory_id}' not found")
                row.active = bool(active)
                row.updated_at = utcnow()
                user_id = row.user_id
            col = self.collection
            existing = col.get(where={"memory_id": memory_id}, include=["metadatas"])
            ids = existing.get("ids") or []
            if ids:
                metadatas = []
                for md in existing.get("metadatas") or []:
                    md = dict(md or {})
                    md["active"] = bool(active)
                    metadatas.append(md)
                col.update(ids=ids, metadatas=metadatas)
            memory = self.get_memory(memory_id)
            assert memory is not None and memory.user_id == user_id
            return memory

    def delete_memory(self, memory_id: str) -> bool:
        with self._lock:
            with session_scope(self.settings.db_url) as session:
                row = session.get(MemoryRow, memory_id)
                if row is None:
                    return False
                session.delete(row)
            self.collection.delete(where={"memory_id": memory_id})
            return True

    def delete_all(self, user_id: str) -> int:
        """Delete every memory for a user from Chroma and SQLite."""
        with self._lock:
            self.collection.delete(where={"user_id": user_id})
            with session_scope(self.settings.db_url) as session:
                rows = session.execute(select(MemoryRow).where(MemoryRow.user_id == user_id)).scalars().all()
                for row in rows:
                    session.delete(row)
                return len(rows)

    def export_user(self, user_id: str) -> dict[str, Any]:
        profile = self.get_profile(user_id)
        return {
            "exported_at": utcnow().isoformat(),
            "user_id": user_id,
            "profile": profile.model_dump(mode="json") if profile else None,
            "memories": [m.to_public() for m in self.list_memories(user_id, include_inactive=True)],
        }

    # ----------------------------------------------------------- debugging
    def chroma_count(self, user_id: str | None = None) -> int:
        col = self.collection
        if user_id is None:
            return int(col.count())
        got = col.get(where={"user_id": user_id}, include=[])
        return len(got.get("ids") or [])

    def chroma_memory_ids(self, user_id: str) -> set[str]:
        got = self.collection.get(where={"user_id": user_id}, include=["metadatas"])
        return {str((md or {}).get("memory_id")) for md in (got.get("metadatas") or [])}

    def rebuild_chroma(self) -> int:
        """Re-embed everything from SQLite (used after changing embedding model)."""
        with self._lock:
            self.reset_collection()
            total = 0
            with session_scope(self.settings.db_url) as session:
                rows = session.execute(select(MemoryRow)).scalars().all()
                memories = [row_to_memory(r) for r in rows]
            for memory in memories:
                total += self._add_to_chroma(memory)
            return total
