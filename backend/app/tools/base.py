"""Tool base classes and shared context."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, ClassVar

from pydantic import BaseModel


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class ToolContext:
    """Everything a tool may read. Tools are read-only: no bookings, no payments, no writes."""

    user_id: str
    settings: Any
    store: Any
    retriever: Any
    http: Any = None
    now: datetime = field(default_factory=utcnow)
    mocks: dict[str, Any] = field(default_factory=dict)

    @property
    def today(self) -> date:
        return self.now.date()


@dataclass
class RawToolResult:
    data: Any
    summary: str
    limitations: list[str] = field(default_factory=list)
    untrusted: bool = False
    llm_content: str | None = None
    injection_flags: list[str] = field(default_factory=list)


def compact_json(data: Any, max_chars: int = 2600) -> str:
    text = json.dumps(data, ensure_ascii=False, default=str)
    if len(text) > max_chars:
        text = text[: max(0, max_chars - 1)].rstrip() + "…"
    return text


class BaseTool(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    usage: ClassVar[str] = ""
    args_model: ClassVar[type[BaseModel]]
    fallback_note: ClassVar[str] = ""
    label: ClassVar[str] = ""

    @abstractmethod
    async def _run(self, args: Any, ctx: ToolContext) -> RawToolResult:
        """Execute the tool. Raising any exception triggers the graceful fallback."""

    def summarize(self, args: dict[str, Any], data: Any) -> str:
        return f"{self.label or self.name}: done"

    @classmethod
    def spec(cls) -> dict[str, Any]:
        schema = cls.args_model.model_json_schema()
        schema.pop("title", None)
        return {
            "name": cls.name,
            "description": cls.description,
            "usage": cls.usage,
            "args_schema": schema,
        }

    @classmethod
    def invalid_args_summary(cls, error: str) -> str:
        return f"Invalid args for {cls.name}"
