"""Small JSON HTTP client with an on-disk TTL cache (keeps free APIs from rate-limiting us)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx


class HttpClient:
    def __init__(
        self,
        cache_dir: Path | str,
        user_agent: str = "TasteTrip/0.1",
        timeout_s: float = 7.5,
        *,
        transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=timeout_s,
            headers={"User-Agent": user_agent},
            transport=transport,
            follow_redirects=True,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    # ------------------------------------------------------------- cache
    def _cache_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.json"

    def cache_get(self, key: str, ttl_s: float, now_ts: float | None = None) -> Any | None:
        if ttl_s <= 0:
            return None
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        stored_at = float(payload.get("stored_at", 0))
        if (now_ts if now_ts is not None else time.time()) - stored_at > ttl_s:
            return None
        return payload.get("value")

    def cache_set(self, key: str, value: Any, now_ts: float | None = None) -> None:
        path = self._cache_path(key)
        payload = {"stored_at": now_ts if now_ts is not None else time.time(), "value": value}
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        except OSError:
            pass

    @staticmethod
    def make_key(url: str, params: dict[str, Any] | None = None) -> str:
        items = sorted((str(k), str(v)) for k, v in (params or {}).items() if v is not None)
        return url + "?" + "&".join(f"{k}={v}" for k, v in items)

    async def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        *,
        headers: dict[str, str] | None = None,
        cache_key: str | None = None,
        ttl_s: float = 0.0,
        now_ts: float | None = None,
    ) -> Any:
        key = cache_key or self.make_key(url, params)
        if ttl_s > 0:
            cached = self.cache_get(key, ttl_s, now_ts)
            if cached is not None:
                return cached
        response = await self._client.get(url, params=params, headers=headers)
        response.raise_for_status()
        data = response.json()
        if ttl_s > 0:
            self.cache_set(key, data, now_ts)
        return data
