"""Tool 3: get_distance_and_travel_time (Nominatim geocoding + OSRM road routing)."""
from __future__ import annotations

import math
from typing import Any

from app.schemas.tools import DistanceArgs
from app.tools.base import BaseTool, RawToolResult, ToolContext, compact_json
from app.tools.geocode import geocode_nominatim

OSRM_ROUTE_URL = "https://router.project-osrm.org/route/v1/driving/{coords}"

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def format_duration(hours: float) -> str:
    total_minutes = int(round(hours * 60))
    h, m = divmod(total_minutes, 60)
    if h and m:
        return f"{h}h {m:02d}m"
    if h:
        return f"{h}h"
    return f"{m}m"


class DistanceTool(BaseTool):
    name = "get_distance_and_travel_time"
    label = "Distance"
    description = "Road distance and driving time between two cities/places using OpenStreetMap (Nominatim + OSRM), with a great-circle fallback."
    usage = (
        "Pass city names, e.g. {\"origin\": \"Delhi\", \"destination\": \"Jaipur\"}. "
        "The result suggests a mode: road, road_or_train, rail_or_flight or flight."
    )
    args_model = DistanceArgs
    fallback_note = "Distance and travel time unavailable; travel estimates are assumptions."

    async def _run(self, args: DistanceArgs, ctx: ToolContext) -> RawToolResult:
        origin_raw, dest_raw = args.origin.strip(), args.destination.strip()
        if origin_raw.lower() == dest_raw.lower():
            data = {
                "origin": origin_raw,
                "destination": dest_raw,
                "same_city": True,
                "great_circle_km": 0.0,
                "road_distance_km": 0.0,
                "road_duration_hours": 0.0,
                "road_duration_text": "0m",
                "road_practical": True,
                "mode_hint": "none",
                "flight_estimate_hours": None,
                "note": "Origin and destination are the same city; no intercity travel needed.",
            }
            return RawToolResult(
                data=data,
                summary=f"Same city: {origin_raw} (no intercity travel needed)",
                llm_content=compact_json(data, ctx.settings.max_tool_outputs_chars),
            )

        o = await geocode_nominatim(origin_raw, ctx)
        d = await geocode_nominatim(dest_raw, ctx)
        gc = haversine_km(o["latitude"], o["longitude"], d["latitude"], d["longitude"])

        road_km: float | None = None
        road_h: float | None = None
        route_note = ""
        coords = f"{o['longitude']:.5f},{o['latitude']:.5f};{d['longitude']:.5f},{d['latitude']:.5f}"
        try:
            resp = await ctx.http.get_json(
                OSRM_ROUTE_URL.format(coords=coords),
                {"overview": "false", "alternatives": "false", "steps": "false"},
                cache_key=f"osrm|{coords}",
                ttl_s=ctx.settings.route_cache_ttl_hours * 3600,
                now_ts=ctx.now.timestamp(),
            )
            routes = resp.get("routes") or []
            if resp.get("code") not in (None, "Ok") or not routes:
                raise ValueError(f"OSRM returned code={resp.get('code')}")
            road_km = round(float(routes[0]["distance"]) / 1000.0, 1)
            road_h = round(float(routes[0]["duration"]) / 3600.0, 2)
        except Exception as exc:  # graceful degradation to great-circle only
            route_note = f"OSRM road routing failed ({type(exc).__name__}); showing great-circle distance only."

        # A "road route" that is more than 3x the straight line (or > 1200 km) is not a practical drive.
        road_practical = bool(
            road_km is not None
            and road_h is not None
            and road_km <= max(1200.0, 3.0 * gc)
            and not (gc > 400 and road_km > 2.5 * gc)
        )

        if road_practical:
            assert road_km is not None
            if road_km <= 450:
                mode_hint = "road"
            elif road_km <= 1000:
                mode_hint = "road_or_train"
            else:
                mode_hint = "flight"
            note = "Road distance and driving duration from OSRM (OpenStreetMap), excluding stops and traffic."
        else:
            if road_km is not None:
                route_note = (
                    f"OSRM returned a {road_km:.0f} km road route, which is not a practical drive "
                    f"(straight-line distance is {gc:.0f} km)."
                )
            mode_hint = "road" if gc <= 250 else ("rail_or_flight" if gc <= 1200 else "flight")
            note = "No practical road route; use the great-circle distance and prefer train or flight."

        flight_hours = round(gc / 750.0 + 2.5, 1) if gc >= 300 else None
        data: dict[str, Any] = {
            "origin": o["name"],
            "destination": d["name"],
            "origin_display": o["display_name"],
            "destination_display": d["display_name"],
            "same_city": False,
            "great_circle_km": round(gc, 1),
            "road_distance_km": road_km,
            "road_duration_hours": road_h,
            "road_duration_text": format_duration(road_h) if road_h is not None else None,
            "road_practical": road_practical,
            "mode_hint": mode_hint,
            "flight_estimate_hours": flight_hours,
            "coords": {
                "origin": {"lat": o["latitude"], "lon": o["longitude"]},
                "destination": {"lat": d["latitude"], "lon": d["longitude"]},
            },
            "note": note,
        }
        if flight_hours is not None:
            data["flight_estimate_note"] = "Rough flight time = great-circle / 750 km/h + 2.5 h airport overhead; verify before booking."
        if route_note:
            data["routing_note"] = route_note

        o_name, d_name = origin_raw, dest_raw
        if road_practical and road_km is not None and road_h is not None:
            summary = f"Distance {o_name} → {d_name}: {road_km:.0f} km ({format_duration(road_h)} by road)"
        else:
            summary = f"Distance {o_name} → {d_name}: {gc:.0f} km apart ({mode_hint.replace('_', ' ')} suggested; no practical road route)"
        return RawToolResult(data=data, summary=summary, llm_content=compact_json(data, ctx.settings.max_tool_outputs_chars))

    def summarize(self, args: dict[str, Any], data: Any) -> str:
        data = data or {}
        o, d = args.get("origin", "?"), args.get("destination", "?")
        if data.get("same_city"):
            return f"Same city: {o} (no intercity travel needed)"
        if data.get("road_practical") and data.get("road_distance_km") is not None:
            return f"Distance {o} → {d}: {float(data['road_distance_km']):.0f} km ({data.get('road_duration_text') or format_duration(float(data.get('road_duration_hours') or 0))} by road)"
        if data.get("great_circle_km") is not None:
            return f"Distance {o} → {d}: {float(data['great_circle_km']):.0f} km apart ({str(data.get('mode_hint', 'travel')).replace('_', ' ')} suggested)"
        return f"Distance {o} → {d}"
