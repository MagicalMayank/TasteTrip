"""Tool 1: search_personal_memory - ranked personal memories (metadata filter + recency)."""
from __future__ import annotations

from typing import Any

from app.schemas.tools import MemorySearchArgs
from app.tools.base import BaseTool, RawToolResult, ToolContext, compact_json


class MemorySearchTool(BaseTool):
    name = "search_personal_memory"
    label = "Memory"
    description = "Search the traveler's own travel memories (past itineraries, saved places, packing lists, budget notes, reflections). Respects 'don't use' toggles and returns the most relevant, recent items."
    usage = (
        "Use when you need memories not already in context, e.g. {\"query\": \"saved cafes in Udaipur\", "
        "\"doc_type\": \"saved_place\", \"top_k\": 3}. doc_type is optional. top_k is 1-6."
    )
    args_model = MemorySearchArgs
    fallback_note = "Personal memory search unavailable; plan made without those memories."

    async def _run(self, args: MemorySearchArgs, ctx: ToolContext) -> RawToolResult:
        hits = ctx.retriever.retrieve(
            ctx.user_id,
            args.query,
            doc_type=args.doc_type,
            top_k=args.top_k,
        )
        data: dict[str, Any] = {
            "query": args.query,
            "doc_type": args.doc_type.value if args.doc_type else None,
            "count": len(hits),
            "memories": [
                {
                    "memory_id": h.memory_id,
                    "doc_type": h.doc_type.value,
                    "title": h.title,
                    "date": h.date.date().isoformat(),
                    "text": h.text,
                    "metadata": h.metadata,
                    "similarity": h.similarity,
                    "recency": h.recency,
                    "score": h.score,
                }
                for h in hits
            ],
        }
        summary = f"Searched personal memory: \"{args.query}\" ({len(hits)} matches)"
        if not hits:
            data["note"] = "No active memories matched. Do not invent memories."
        return RawToolResult(data=data, summary=summary, llm_content=compact_json(data, ctx.settings.max_tool_outputs_chars))

    def summarize(self, args: dict[str, Any], data: Any) -> str:
        data = data or {}
        return f"Searched personal memory: \"{args.get('query', '')}\" ({data.get('count', 0)} matches)"
