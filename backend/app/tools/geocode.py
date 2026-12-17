"""Geocoding helpers: Open-Meteo geocoding (for weather) and Nominatim (for routing)."""
from __future__ import annotations

from typing import Any

from app.tools.base import ToolContext
from app.tools.http import HttpClient

OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"


def _client(ctx: ToolContext) -> HttpClient:
    if ctx.http is None:  # pragma: no cover - toolkit always injects one
        raise RuntimeError("tool context has no HTTP client")
    return ctx.http


async def geocode_open_meteo(city: str, ctx: ToolContext) -> dict[str, Any]:
    settings = ctx.settings
    ttl = settings.geo_cache_ttl_days * 86400
    key = f"om-geocode|{city.strip().lower()}"
    client = _client(ctx)
    cached = client.cache_get(key, ttl, now_ts=ctx.now.timestamp())
    if cached is not None:
        return cached
    data = await client.get_json(
        OPEN_METEO_GEOCODE_URL,
        {"name": city.strip(), "count": 1, "language": "en", "format": "json"},
    )
    results = (data or {}).get("results") or []
    if not results:
        raise LookupError(f"could not geocode city '{city}'")
    top = results[0]
    geo = {
        "name": top.get("name") or city,
        "country": top.get("country"),
        "country_code": top.get("country_code"),
        "admin1": top.get("admin1"),
        "latitude": float(top["latitude"]),
        "longitude": float(top["longitude"]),
        "timezone": top.get("timezone"),
    }
    client.cache_set(key, geo, now_ts=ctx.now.timestamp())
    return geo


async def geocode_nominatim(place: str, ctx: ToolContext) -> dict[str, Any]:
    settings = ctx.settings
    ttl = settings.geo_cache_ttl_days * 86400
    key = f"nominatim|{place.strip().lower()}"
    client = _client(ctx)
    cached = client.cache_get(key, ttl, now_ts=ctx.now.timestamp())
    if cached is not None:
        return cached
    data = await client.get_json(
        NOMINATIM_SEARCH_URL,
        {"q": place.strip(), "format": "jsonv2", "limit": 1, "addressdetails": 0},
        headers={"User-Agent": settings.http_user_agent, "Accept-Language": "en"},
    )
    if not data:
        raise LookupError(f"could not geocode place '{place}'")
    top = data[0]
    display = str(top.get("display_name") or place)
    geo = {
        "name": str(top.get("name") or display.split(",")[0]).strip(),
        "display_name": display[:160],
        "latitude": float(top["lat"]),
        "longitude": float(top["lon"]),
    }
    client.cache_set(key, geo, now_ts=ctx.now.timestamp())
    return geo
