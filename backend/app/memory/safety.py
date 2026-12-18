"""Memory safety layer: cap, dedupe and conflict resolution (Phase 3).

Retrieval can return several chunks of the same memory and, for long-lived
travelers, older notes that directly contradict newer ones (e.g. a 2024 note
loving a place that a 2025 reflection says to avoid).  This module:

1. deduplicates chunks and keeps one representative per ``memory_id`` (preferring
   the overview chunk ``::c0``),
2. caps the number of distinct memories handed to the planner,
3. detects contradicting older/newer memories on the same topic, prefers the
   newer one (recency wins) and records a :class:`MemoryConflict` explaining the
   resolution, and marks the superseded memory so it is excluded from context.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from app.schemas.memory import MemoryConflict, RetrievedMemory
from app.schemas.profile import UserProfile

_POSITIVE_WORDS = (
    "loved", "love", "great", "amazing", "excellent", "perfect", "favourite", "favorite",
    "worth it", "recommend", "enjoyed", "wonderful", "best", "delightful", "ideal", "would return",
)
_NEGATIVE_WORDS = (
    "hated", "hate", "avoid", "terrible", "awful", "overrated", "disappointed", "never again",
    "regret", "worst", "waste", "not worth", "too crowded", "ruined", "would not return",
)
_REVERSAL_PHRASES = (
    "changed my mind", "now i prefer", "now i avoid", "no longer", "these days i", "actually prefer",
    "on second thought", "used to love", "used to like",
)


def _date_key(value: Any) -> float:
    if isinstance(value, datetime):
        return value.timestamp()
    try:
        text = str(value).replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
        return dt.timestamp()
    except Exception:
        return 0.0


def _metadata(memory: RetrievedMemory) -> dict[str, Any]:
    return memory.metadata or {}


def _topic(memory: RetrievedMemory) -> str | None:
    """A coarse topic key used to decide whether two memories can conflict.

    Reflections/itineraries/budget notes are grouped by destination, while saved
    places and packing lists are grouped per named place/list (two different
    cafes in the same city are not in conflict with each other).
    """
    meta = _metadata(memory)
    doc_type = getattr(memory.doc_type, "value", str(memory.doc_type))
    title = re.sub(r"[^a-z0-9]+", " ", (memory.title or "").lower()).strip()
    if doc_type in ("saved_place", "packing_list"):
        return f"{doc_type}:{title}" if title else None
    for key in ("destination", "city", "topic", "subject"):
        value = meta.get(key)
        if isinstance(value, str) and value.strip():
            return f"{key}:{value.strip().lower()}"
    if title:
        return f"title:{title}"
    return None


def _stance(memory: RetrievedMemory) -> tuple[int, str]:
    """Return (+1 positive, -1 negative, 0 neutral) and a short stance label."""
    meta = _metadata(memory)
    sentiment = str(meta.get("sentiment") or "").strip().lower()
    if sentiment in ("positive", "negative"):
        return (1 if sentiment == "positive" else -1), sentiment
    if sentiment in ("mixed", "neutral"):
        return 0, sentiment

    # Explicit stance field (useful for custom/reflection memories).
    for key in ("stance", "opinion", "verdict"):
        value = str(meta.get(key) or "").strip().lower()
        if value in ("positive", "pro", "like", "loved", "recommend"):
            return 1, value
        if value in ("negative", "con", "dislike", "hated", "avoid"):
            return -1, value

    text = f"{memory.title or ''} {memory.text or ''}".lower()
    pos = sum(1 for w in _POSITIVE_WORDS if w in text)
    neg = sum(1 for w in _NEGATIVE_WORDS if w in text)
    if pos > neg:
        return 1, "positive"
    if neg > pos:
        return -1, "negative"
    return 0, "neutral"


def _has_reversal(memory: RetrievedMemory) -> bool:
    text = f"{memory.title or ''} {memory.text or ''}".lower()
    return any(p in text for p in _REVERSAL_PHRASES)


def detect_memory_conflicts(
    memories: list[RetrievedMemory],
    *,
    profile: UserProfile | None = None,
    now: datetime | None = None,
) -> list[MemoryConflict]:
    """Find pairs of memories on the same topic with opposing stances.

    Resolution policy: the **newer** memory wins.  For equal dates the one with
    the higher retrieval score wins (deterministic tie-break by memory_id).
    """
    conflicts: list[MemoryConflict] = []
    grouped: dict[str, list[RetrievedMemory]] = {}
    for memory in memories:
        topic = _topic(memory)
        if topic is None:
            continue
        grouped.setdefault(topic, []).append(memory)

    for topic, items in grouped.items():
        if len(items) < 2:
            continue
        # Compare every pair; usually there are at most 2-4 memories per topic.
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                sign_a, stance_a = _stance(a)
                sign_b, stance_b = _stance(b)
                opposing = sign_a * sign_b < 0
                reversal = (_has_reversal(b) and _date_key(b.date) > _date_key(a.date)) or (
                    _has_reversal(a) and _date_key(a.date) > _date_key(b.date)
                )
                if not (opposing or reversal):
                    continue

                # Determine the newer memory (date, then score, then id).
                if (_date_key(b.date), b.score, b.memory_id) > (_date_key(a.date), a.score, a.memory_id):
                    older, newer = a, b
                    older_stance, newer_stance = stance_a, stance_b
                else:
                    older, newer = b, a
                    older_stance, newer_stance = stance_b, stance_a

                reason = (
                    f"Kept newer memory '{newer.title}' ({str(newer.date)[:10]}) over older "
                    f"'{older.title}' ({str(older.date)[:10]}) on {topic.split(':', 1)[-1]}; recency wins."
                )
                conflicts.append(
                    MemoryConflict(
                        topic=topic.split(":", 1)[-1],
                        older_memory_id=older.memory_id,
                        older_date=older.date,
                        older_stance=older_stance,
                        newer_memory_id=newer.memory_id,
                        newer_date=newer.date,
                        newer_stance=newer_stance,
                        resolution=reason,
                        used_memory_id=newer.memory_id,
                    )
                )
                older.superseded_by = newer.memory_id
    return conflicts


def resolve_memory_conflicts(
    hits: list[RetrievedMemory],
    *,
    profile: UserProfile | None = None,
    now: datetime | None = None,
    max_items: int = 6,
) -> tuple[list[RetrievedMemory], list[MemoryConflict]]:
    """Dedupe chunks, cap distinct memories, then resolve older/newer conflicts."""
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

    # Conflict detection only among the capped, deduped candidates.
    conflicts = detect_memory_conflicts(out, profile=profile, now=now)
    superseded = {c.older_memory_id for c in conflicts if c.used_memory_id != c.older_memory_id}
    if superseded:
        out = [m for m in out if m.memory_id not in superseded]
    # Re-number ranks so refs/ranking stay consistent after dropping superseded memories.
    for idx, memory in enumerate(out, start=1):
        memory.rank = idx
    return out, conflicts
