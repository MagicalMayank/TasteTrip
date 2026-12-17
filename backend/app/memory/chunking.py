"""Chunk documents by type, keeping metadata on every chunk."""
from __future__ import annotations

from dataclasses import dataclass

from app.schemas.memory import MemoryDoc, MemoryType


@dataclass
class ChunkDraft:
    chunk_index: int
    chunk_kind: str
    text: str


def _year(memory: MemoryDoc) -> str:
    return memory.date.strftime("%Y")


def _header(memory: MemoryDoc) -> str:
    meta = memory.metadata
    dt = memory.doc_type
    if dt == MemoryType.past_itinerary:
        return (
            f"{memory.title or meta['destination'] + ' trip'} — {meta['destination']}, {meta['season']} {_year(memory)} "
            f"(pace: {meta['pace']}, budget tier: {meta['budget_tier']}, rated {meta['rating']}/5)"
        )
    if dt == MemoryType.packing_list:
        return f"{memory.title or 'Packing list'} — {meta['trip_type']}, {meta['season']}, {meta['duration_days']} days"
    if dt == MemoryType.saved_place:
        return f"{memory.title or meta['city'] + ' place'} — {meta['category']} in {meta['city']}"
    if dt == MemoryType.budget_note:
        cur = meta["currency"]
        return (
            f"{memory.title or meta['destination'] + ' budget note'} — {meta['destination']} budget note "
            f"({cur} {meta['daily_avg']:,.0f}/day average)"
        )
    # reflection
    return f"{memory.title or 'Reflection'} — reflection on {meta['destination']} ({meta['sentiment']})"


def chunk_memory(memory: MemoryDoc) -> list[ChunkDraft]:
    """Return ordered chunks for a memory.

    - past_itinerary: overview chunk + one chunk per day
    - packing_list: one self-contained checklist chunk (a checklist is only useful complete)
    - saved_place / budget_note / reflection: a single chunk
    """
    header = _header(memory)
    chunks: list[ChunkDraft] = []
    meta = memory.metadata

    if memory.doc_type == MemoryType.past_itinerary:
        if memory.text.strip():
            chunks.append(ChunkDraft(0, "overview", f"{header}\nOverview: {memory.text.strip()}"))
        for d in memory.days:
            title = f" — {d.title}" if d.title else ""
            chunks.append(ChunkDraft(len(chunks), "day", f"{header}\nDay {d.day}{title}: {d.text.strip()}"))

    elif memory.doc_type == MemoryType.packing_list:
        # A packing list is one self-contained chunk: a checklist is only useful complete.
        lines = []
        if memory.text.strip():
            lines.append(f"Overview: {memory.text.strip()}")
        if memory.groups:
            lines.append("Items by category:")
            for category, items in memory.groups.items():
                if items:
                    lines.append(f"- {category}: {', '.join(items)}")
        body = "\n".join(lines) if lines else (memory.text.strip() or memory.title)
        chunks.append(ChunkDraft(0, "checklist", f"{header}\n{body}"))

    elif memory.doc_type == MemoryType.saved_place:
        vibes = ", ".join(meta.get("vibe_tags") or []) or "no tags"
        body = memory.text.strip() or memory.title
        chunks.append(ChunkDraft(0, "place", f"{header}. Vibe: {vibes}.\n{body}"))

    elif memory.doc_type == MemoryType.budget_note:
        splurges = ", ".join(meta.get("splurge_items") or []) or "none"
        body = memory.text.strip() or memory.title
        chunks.append(
            ChunkDraft(0, "note", f"{header}. Splurge items: {splurges}.\n{body}")
        )

    else:  # reflection
        body = memory.text.strip() or memory.title
        chunks.append(ChunkDraft(0, "reflection", f"{header}\n{body}"))

    if not chunks:
        # Always keep at least one searchable chunk.
        body = memory.text.strip() or memory.title or meta.get("destination", "memory")
        chunks.append(ChunkDraft(0, "document", f"{header}\n{body}"))
    return chunks
