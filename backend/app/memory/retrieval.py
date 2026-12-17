"""Retrieval: metadata filter first, then semantic top-k, then recency weighting.

Pipeline:
1. ``where`` filter (user_id, active, doc_type, scalar metadata) is applied inside Chroma.
2. List-valued metadata filters (e.g. vibe_tags) are applied to the filtered candidates.
3. Candidates are ranked by ``score = similarity * ((1 - w) + w * recency)`` where
   ``recency = 0.5 ** (age_days / half_life_days)`` - newer memories get a bounded boost.
4. At most ``max_chunks_per_memory`` chunks per memory and at most ``k <= 6`` chunks.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Iterable

from app.config import Settings
from app.memory.embeddings import Embedder
from app.memory.store import PUSHDOWN_FIELDS, TravelMemoryStore
from app.schemas.memory import MemoryType, RetrievedMemory

LIST_FIELDS = {"vibe_tags", "splurge_items"}
MAX_K = 6


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _doc_types(doc_type: Any) -> list[str]:
    if doc_type is None:
        return []
    if isinstance(doc_type, (list, tuple, set)):
        items: Iterable[Any] = doc_type
    else:
        items = [doc_type]
    out = []
    for item in items:
        if isinstance(item, MemoryType):
            out.append(item.value)
        else:
            out.append(MemoryType(str(item)).value)
    return out


def build_where(
    user_id: str,
    doc_type: Any = None,
    filters: dict[str, Any] | None = None,
    include_inactive: bool = False,
) -> dict[str, Any]:
    """Build a Chroma `where` clause from user + doc_type + scalar metadata filters."""
    conds: list[dict[str, Any]] = [{"user_id": user_id}]
    if not include_inactive:
        conds.append({"active": True})

    dts = _doc_types(doc_type)
    if dts:
        conds.append({"doc_type": dts[0]} if len(dts) == 1 else {"doc_type": {"$in": dts}})

    for key, value in (filters or {}).items():
        if value is None or value == "" or value == []:
            continue
        if key == "doc_type":
            dt_list = _doc_types(value)
            if dt_list:
                conds.append({"doc_type": dt_list[0]} if len(dt_list) == 1 else {"doc_type": {"$in": dt_list}})
            continue
        if key in LIST_FIELDS or isinstance(value, (list, tuple, set, dict)):
            continue  # handled in Python after the Chroma query
        if key not in PUSHDOWN_FIELDS:
            continue  # validated against meta_json in Python
        conds.append({key: value})

    return conds[0] if len(conds) == 1 else {"$and": conds}


def _normalise_tags(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip().lower() for v in value.split(",") if v.strip()]
    return [str(v).strip().lower() for v in value if str(v).strip()]


def passes_post_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    """Apply list-valued / non-pushdown filters against the chunk's full metadata."""
    if not filters:
        return True
    for key, value in filters.items():
        if value is None or value == "" or value == []:
            continue
        if key in PUSHDOWN_FIELDS or key == "doc_type":
            continue
        if key in LIST_FIELDS:
            wanted = _normalise_tags(value)
            have = _normalise_tags(metadata.get(key))
            if wanted and not any(
                w == h or w in h for w in wanted for h in have
            ):
                return False
            continue
        # Unknown scalar key: compare directly.
        actual = metadata.get(key)
        if isinstance(value, (list, tuple, set)):
            if actual not in value:
                return False
        elif actual != value:
            return False
    return True


class MemoryRetriever:
    def __init__(
        self,
        store: TravelMemoryStore,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or store.settings
        self.embedder = embedder or store.embedder

    def retrieve(
        self,
        user_id: str,
        query: str,
        *,
        doc_type: Any = None,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
        include_inactive: bool = False,
        now: datetime | None = None,
        half_life_days: float | None = None,
        recency_weight: float | None = None,
    ) -> list[RetrievedMemory]:
        query = (query or "").strip()
        if not query:
            return []
        k = max(1, min(int(top_k or 5), int(self.settings.max_memories), MAX_K))
        hl = float(half_life_days or self.settings.recency_half_life_days)
        w = float(self.settings.recency_weight if recency_weight is None else recency_weight)
        w = max(0.0, min(1.0, w))
        now_dt = now or _utcnow()
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        now_ts = now_dt.timestamp()

        where = build_where(user_id, doc_type, filters, include_inactive=include_inactive)
        col = self.store.collection
        matched = col.get(where=where, include=[])
        n = len(matched.get("ids") or [])
        if n == 0:
            return []

        qvec = self.embedder.encode_one(query)
        res = col.query(
            query_embeddings=[qvec],
            n_results=n,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        candidates: list[RetrievedMemory] = []
        for i, chunk_id in enumerate(ids):
            md = dict(metas[i] or {})
            meta = json.loads(md.get("meta_json") or "{}")
            if not passes_post_filters(meta, filters):
                continue
            distance = float(dists[i]) if dists[i] is not None else 1.0
            similarity = max(0.0, min(1.0, 1.0 - distance))
            date_ts = float(md.get("date_ts") or 0.0)
            date = datetime.fromtimestamp(date_ts, tz=timezone.utc)
            age_days = max(0.0, (now_ts - date_ts) / 86400.0)
            recency = 0.5 ** (age_days / hl) if hl > 0 else 1.0
            score = similarity * ((1.0 - w) + w * recency)
            candidates.append(
                RetrievedMemory(
                    memory_id=str(md.get("memory_id")),
                    chunk_id=str(chunk_id),
                    user_id=str(md.get("user_id") or user_id),
                    doc_type=MemoryType(str(md.get("doc_type"))),
                    title=str(md.get("title") or ""),
                    text=str(docs[i] or ""),
                    date=date,
                    source=str(md.get("source") or "manual"),
                    metadata=meta,
                    similarity=round(similarity, 4),
                    recency=round(recency, 4),
                    score=round(score, 4),
                    rank=0,
                    superseded_by=None,
                )
            )

        candidates.sort(key=lambda m: (-m.score, -m.date.timestamp(), m.chunk_id))
        per_memory: dict[str, int] = {}
        picked: list[RetrievedMemory] = []
        for cand in candidates:
            count = per_memory.get(cand.memory_id, 0)
            if count >= self.settings.max_chunks_per_memory:
                continue
            per_memory[cand.memory_id] = count + 1
            picked.append(cand)
            if len(picked) >= k:
                break
        for idx, item in enumerate(picked, start=1):
            item.rank = idx
        return picked
