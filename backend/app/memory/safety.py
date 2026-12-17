"""Memory safety layer (expanded in Phase 3): cap, dedupe and conflict resolution."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from app.schemas.memory import MemoryConflict, RetrievedMemory
from app.schemas.profile import UserProfile


def resolve_memory_conflicts(
    hits: list[RetrievedMemory],
    *,
    profile: UserProfile | None = None,
    now: datetime | None = None,
    max_items: int = 6,
) -> tuple[list[RetrievedMemory], list[MemoryConflict]]:
    """Phase-2 baseline: dedupe chunks and cap the number of distinct memories."""
    out: list[RetrievedMemory] = []
    seen_chunks: set[str] = set()
    by_memory_idx: dict[str, int] = {}
    for hit in hits:
        if hit.chunk_id in seen_chunks:
            continue
        if hit.memory_id in by_memory_idx:
            # Keep one representative chunk per memory_id; prefer the overview (::c0) chunk when present.
            if hit.chunk_id.endswith("::c0"):
                idx = by_memory_idx[hit.memory_id]
                if not out[idx].chunk_id.endswith("::c0"):
                    rep = hit.model_copy(deep=True)
                    rep.similarity = max(rep.similarity, out[idx].similarity)
                    rep.score = max(rep.score, out[idx].score)
                    out[idx] = rep
            seen_chunks.add(hit.chunk_id)
            continue
        if len(by_memory_idx) >= max_items:
            continue
        seen_chunks.add(hit.chunk_id)
        by_memory_idx[hit.memory_id] = len(out)
        out.append(hit.model_copy(deep=True))
    return out, []
