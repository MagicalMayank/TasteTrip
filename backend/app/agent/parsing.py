"""Lenient JSON extraction and validation for LLM outputs."""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app.schemas.itinerary import DraftItinerary


def strip_code_fences(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", t)
        t = re.sub(r"\s*```\s*$", "", t)
    return t.strip()


def _remove_trailing_commas(text: str) -> str:
    return re.sub(r",(\s*[}\]])", r"\1", text)


def loads_lenient(text: str) -> Any:
    """Parse JSON from an LLM reply: tolerates fences, surrounding prose and trailing commas."""
    t = strip_code_fences(text)
    attempts = [t]
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end > start:
        attempts.append(t[start : end + 1])
    attempts += [_remove_trailing_commas(a) for a in list(attempts)]
    # Common LLM glitch: Python-style True/False/None instead of JSON literals.
    attempts += [
        re.sub(r"\b(True|False|None)\b", lambda m: {"True": "true", "False": "false", "None": "null"}[m.group(1)], a)
        for a in list(attempts)
    ]
    last_error: Exception | None = None
    for candidate in attempts:
        try:
            return json.loads(candidate)
        except (ValueError, TypeError) as exc:
            last_error = exc
    raise ValueError(f"invalid JSON: {last_error}")


# ------------------------------------------------------------------ planner
_ACTION_ALIASES = {
    "call_tool": "call_tool",
    "tool_call": "call_tool",
    "tool": "call_tool",
    "use_tool": "call_tool",
    "call": "call_tool",
    "act": "call_tool",
    "finish_research": "finish_research",
    "finish": "finish_research",
    "done": "finish_research",
    "final": "finish_research",
    "draft": "finish_research",
    "respond": "finish_research",
    "finish_and_draft": "finish_research",
    "clarify": "clarify",
    "ask": "clarify",
    "clarification": "clarify",
    "question": "clarify",
    "refuse": "refuse",
    "refusal": "refuse",
    "reject": "refuse",
    "impossible": "refuse",
}


class PlannerDecision(BaseModel):
    thought: str = ""
    action: Literal["call_tool", "finish_research", "clarify", "refuse"]
    tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    question: str | None = None
    reason: str | None = None


def normalize_decision(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    d = dict(raw)
    action_raw = str(d.get("action") or "").strip().lower().replace(" ", "_").replace("-", "_")
    action = _ACTION_ALIASES.get(action_raw)
    if action is None:
        if d.get("tool"):
            action = "call_tool"
        elif d.get("question") and not d.get("tool"):
            action = "clarify"
        elif d.get("reason") and not d.get("tool") and not d.get("days"):
            # "reason" alone could be a refusal explanation; only treat as refuse when asked to.
            action = "finish_research"
        else:
            action = "finish_research"
    tool = d.get("tool") or d.get("tool_name") or d.get("name")
    args = d.get("args", d.get("arguments", d.get("tool_args", {})))
    if args is None:
        args = {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    if not isinstance(args, dict):
        args = {}
    out = {
        "thought": str(d.get("thought") or d.get("thinking") or d.get("reasoning") or "").strip()[:600],
        "action": action,
        "tool": str(tool).strip() if tool else None,
        "args": args,
        "question": str(d.get("question") or "").strip() or None,
        "reason": str(d.get("reason") or d.get("refusal_reason") or "").strip() or None,
    }
    if action == "call_tool" and not out["tool"]:
        return None
    if action == "clarify" and not out["question"]:
        out["question"] = "Could you share a bit more about where, when and for how long you want to travel?"
    if action == "refuse" and not out["reason"]:
        out["reason"] = "This request cannot be planned as stated."
    return out


def parse_planner_decision(text: str) -> PlannerDecision | None:
    try:
        raw = loads_lenient(text)
    except ValueError:
        return None
    norm = normalize_decision(raw)
    if norm is None:
        return None
    try:
        return PlannerDecision.model_validate(norm)
    except ValidationError:
        return None


# -------------------------------------------------------------------- draft
def format_validation_error(exc: ValidationError, limit: int = 6) -> str:
    parts = []
    for err in exc.errors()[:limit]:
        loc = ".".join(str(p) for p in err.get("loc", ())) or "(root)"
        parts.append(f"{loc}: {err.get('msg')}")
    return "; ".join(parts)


def parse_draft_json(text: str) -> tuple[DraftItinerary | None, str | None]:
    """Return (draft, error). Exactly one of them is None."""
    try:
        raw = loads_lenient(text)
    except ValueError as exc:
        return None, f"Output was not valid JSON ({exc})"
    if not isinstance(raw, dict):
        return None, "Output JSON must be an object"
    try:
        draft = DraftItinerary.model_validate(raw)
    except ValidationError as exc:
        return None, format_validation_error(exc)
    return draft, None
