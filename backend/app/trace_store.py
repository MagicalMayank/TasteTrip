"""File-backed trace recorder (Phase 5).

Every live run (HTTP ``/chat``) is persisted as one JSON document under
``<data_dir>/traces/<run_id>.json`` containing the full :class:`AgentResult`
(final itinerary + verification + trace).  The JSON schema matches the CLI
``--json`` output and the frontend ``AgentResult`` type, so recorded runs can be
replayed in the Trace Replay inspector or scored offline by the eval harness.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.schemas.trace import AgentResult


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TraceRecorder:
    """Simple, thread-safe JSON-per-run trace store."""

    def __init__(self, settings: Settings | None = None, directory: Path | str | None = None) -> None:
        self.settings = settings or get_settings()
        self.directory = Path(directory) if directory else (self.settings.data_dir / "traces")
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, run_id: str) -> Path:
        safe = "".join(ch for ch in str(run_id) if ch.isalnum() or ch in ("-", "_"))
        if not safe:
            raise ValueError("run_id must contain letters, digits, '-' or '_'")
        return self.directory / f"{safe}.json"

    def record(self, result: AgentResult | dict[str, Any]) -> dict[str, Any]:
        """Persist one AgentResult and return its stored record."""
        if isinstance(result, AgentResult):
            payload = result.model_dump(mode="json")
        else:
            payload = AgentResult.model_validate(result).model_dump(mode="json")
        run_id = payload["trace"]["run_id"]
        record = {
            "run_id": run_id,
            "recorded_at": _now_iso(),
            "status": payload.get("status"),
            "user_id": payload["trace"].get("user_id"),
            "model": payload["trace"].get("model"),
            "prompt": payload["trace"].get("prompt"),
            "created_at": payload["trace"].get("created_at"),
            "latency_ms": payload["trace"].get("latency_ms", 0.0),
            "result": payload,
        }
        path = self._path(run_id)
        with self._lock:
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            tmp.replace(path)
        return record

    def get(self, run_id: str) -> dict[str, Any] | None:
        try:
            path = self._path(run_id)
        except ValueError:
            return None
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def get_result(self, run_id: str) -> dict[str, Any] | None:
        record = self.get(run_id)
        return record.get("result") if record else None

    def list(
        self,
        *,
        user_id: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return lightweight metadata records, newest first."""
        items: list[dict[str, Any]] = []
        with self._lock:
            paths = sorted(self.directory.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            for path in paths:
                if path.name.endswith(".tmp"):
                    continue
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if user_id and record.get("user_id") != user_id:
                    continue
                if status and record.get("status") != status:
                    continue
                items.append(
                    {
                        "run_id": record.get("run_id"),
                        "recorded_at": record.get("recorded_at"),
                        "created_at": record.get("created_at"),
                        "status": record.get("status"),
                        "user_id": record.get("user_id"),
                        "model": record.get("model"),
                        "prompt": record.get("prompt"),
                        "latency_ms": record.get("latency_ms", 0.0),
                        "has_itinerary": bool((record.get("result") or {}).get("itinerary")),
                    }
                )
                if limit and len(items) >= int(limit):
                    break
        return items

    def delete(self, run_id: str) -> bool:
        try:
            path = self._path(run_id)
        except ValueError:
            return False
        with self._lock:
            if path.exists():
                path.unlink()
                return True
            return False

    def delete_user(self, user_id: str) -> int:
        """Delete all recorded traces belonging to one traveler."""
        removed = 0
        for item in self.list(user_id=user_id, limit=0):
            if item.get("run_id") and self.delete(str(item["run_id"])):
                removed += 1
        return removed
