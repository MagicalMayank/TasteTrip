"""Tool 2: get_weather_forecast (Open-Meteo, no API key).

- Dates within the next 14 days -> Open-Meteo forecast API.
- Anything further out -> historical climate averages for that month from the
  Open-Meteo archive API (last two complete years).
"""
from __future__ import annotations

import calendar
from datetime import date, timedelta
from statistics import mean
from typing import Any

from app.schemas.tools import WeatherArgs
from app.tools.base import BaseTool, RawToolResult, ToolContext, compact_json
from app.tools.geocode import geocode_open_meteo

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

# WMO weather interpretation codes
_WMO: list[tuple[range, str]] = [
    (range(0, 1), "clear sky"),
    (range(1, 2), "mainly clear"),
    (range(2, 3), "partly cloudy"),
    (range(3, 4), "overcast"),
    (range(45, 49), "fog"),
    (range(51, 58), "drizzle"),
    (range(61, 68), "rain"),
    (range(71, 78), "snow"),
    (range(80, 83), "rain showers"),
    (range(85, 87), "snow showers"),
    (range(95, 100), "thunderstorm"),
]


def describe_wmo(code: Any) -> str:
    try:
        c = int(code)
    except (TypeError, ValueError):
        return "unknown"
    for rng, label in _WMO:
        if c in rng:
            return label
    return "unknown"


def _vals(daily: dict[str, Any], key: str) -> list[float | None]:
    out: list[float | None] = []
    for v in daily.get(key) or []:
        out.append(None if v is None else float(v))
    return out


def _mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(mean(present), 1) if present else None


class WeatherTool(BaseTool):
    name = "get_weather_forecast"
    label = "Weather"
    description = "Get an Open-Meteo weather forecast (next 14 days) or historical climate averages for a month."
    usage = (
        "Use start_date (YYYY-MM-DD) when the trip is within the next 14 days; otherwise pass month (1-12) "
        "to get climate averages. `end_date` is optional. Example: {\"city\": \"Jaipur\", \"start_date\": \"2026-12-24\"} "
        "or {\"city\": \"Jaipur\", \"month\": 12}."
    )
    args_model = WeatherArgs
    fallback_note = "Weather unavailable; plan made without it."

    async def _run(self, args: WeatherArgs, ctx: ToolContext) -> RawToolResult:
        geo = await geocode_open_meteo(args.city, ctx)
        today = ctx.today
        if args.start_date is not None and 0 <= (args.start_date - today).days <= 14:
            return await self._forecast(geo, args, ctx, today)
        month = args.month or (args.start_date.month if args.start_date else None)
        assert month is not None
        return await self._climate_averages(geo, month, ctx, today)

    # ------------------------------------------------------------ forecast
    async def _forecast(self, geo: dict[str, Any], args: WeatherArgs, ctx: ToolContext, today: date) -> RawToolResult:
        start: date = args.start_date  # type: ignore[assignment]
        horizon = today + timedelta(days=14)
        end = args.end_date or (start + timedelta(days=2))
        clamped = False
        if end > horizon:
            end = horizon
            clamped = True
        if end < start:
            end = start
        params = {
            "latitude": geo["latitude"],
            "longitude": geo["longitude"],
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max",
            "timezone": "auto",
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
        }
        resp = await ctx.http.get_json(
            FORECAST_URL,
            params,
            cache_key=f"om-forecast|{geo['latitude']:.3f}|{geo['longitude']:.3f}|{start}|{end}",
            ttl_s=ctx.settings.weather_cache_ttl_hours * 3600,
            now_ts=ctx.now.timestamp(),
        )
        daily = resp.get("daily") or {}
        dates = daily.get("time") or []
        codes = daily.get("weather_code") or []
        tmax = _vals(daily, "temperature_2m_max")
        tmin = _vals(daily, "temperature_2m_min")
        pop = _vals(daily, "precipitation_probability_max")
        wind = _vals(daily, "wind_speed_10m_max")
        days: list[dict[str, Any]] = []
        for i, day in enumerate(dates):
            days.append(
                {
                    "date": day,
                    "tmax_c": tmax[i] if i < len(tmax) else None,
                    "tmin_c": tmin[i] if i < len(tmin) else None,
                    "precip_prob_pct": pop[i] if i < len(pop) else None,
                    "wind_kmh": wind[i] if i < len(wind) else None,
                    "weather": describe_wmo(codes[i] if i < len(codes) else None),
                }
            )
        if not days:
            raise ValueError("Open-Meteo returned no forecast days")
        avg_hi = _mean([d["tmax_c"] for d in days])
        avg_lo = _mean([d["tmin_c"] for d in days])
        data: dict[str, Any] = {
            "city": geo["name"],
            "country": geo.get("country"),
            "mode": "forecast",
            "source": "Open-Meteo forecast API",
            "units": {"temperature": "°C", "wind": "km/h", "precipitation_probability": "%"},
            "requested_start": start.isoformat(),
            "requested_end": (args.end_date or end).isoformat(),
            "forecast_window": {"start": start.isoformat(), "end": end.isoformat()},
            "summary": {"avg_tmax_c": avg_hi, "avg_tmin_c": avg_lo, "weather": days[0]["weather"]},
            "days": days,
        }
        if clamped:
            data["note"] = f"Forecast is only available up to {horizon.isoformat()}; later days were clipped."
        summary = (
            f"Checked Open-Meteo: {geo['name']} forecast {start.strftime('%d %b')}–{end.strftime('%d %b')} "
            f"(avg high {avg_hi}°C, low {avg_lo}°C)"
        )
        return RawToolResult(data=data, summary=summary, llm_content=compact_json(data, ctx.settings.max_tool_outputs_chars))

    # ---------------------------------------------------- climate averages
    async def _climate_averages(self, geo: dict[str, Any], month: int, ctx: ToolContext, today: date) -> RawToolResult:
        month_name = MONTH_NAMES[month - 1]
        years = [today.year - 1, today.year - 2]
        hi: list[float | None] = []
        lo: list[float | None] = []
        precip: list[float | None] = []
        used_years: list[int] = []
        last_error: Exception | None = None
        for year in years:
            last_day = calendar.monthrange(year, month)[1]
            params = {
                "latitude": geo["latitude"],
                "longitude": geo["longitude"],
                "start_date": date(year, month, 1).isoformat(),
                "end_date": date(year, month, last_day).isoformat(),
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                "timezone": "auto",
            }
            try:
                resp = await ctx.http.get_json(
                    ARCHIVE_URL,
                    params,
                    cache_key=f"om-archive|{geo['latitude']:.3f}|{geo['longitude']:.3f}|{year}-{month:02d}",
                    ttl_s=ctx.settings.geo_cache_ttl_days * 86400,
                    now_ts=ctx.now.timestamp(),
                )
            except Exception as exc:  # try the other year
                last_error = exc
                continue
            daily = resp.get("daily") or {}
            y_hi = _vals(daily, "temperature_2m_max")
            y_lo = _vals(daily, "temperature_2m_min")
            y_pr = _vals(daily, "precipitation_sum")
            if not [v for v in y_hi if v is not None]:
                continue
            hi += y_hi
            lo += y_lo
            precip += y_pr
            used_years.append(year)

        if not used_years:
            raise last_error or RuntimeError("Open-Meteo archive returned no data")

        tmax = _mean(hi)
        tmin = _mean(lo)
        wet_days = [p for p in precip if p is not None]
        rainy_share = round(100.0 * sum(1 for p in wet_days if p >= 1.0) / len(wet_days), 0) if wet_days else None
        avg_precip = round(mean(wet_days), 1) if wet_days else None
        averages = {
            "tmax_c": tmax,
            "tmin_c": tmin,
            "precip_mm_per_day": avg_precip,
            "rainy_days_pct": rainy_share,
        }
        data: dict[str, Any] = {
            "city": geo["name"],
            "country": geo.get("country"),
            "mode": "climate_averages",
            "source": "Open-Meteo historical archive (daily reanalysis)",
            "month": month,
            "month_name": month_name,
            "based_on_years": used_years,
            "units": {"temperature": "°C", "precipitation": "mm/day"},
            "averages": averages,
            "note": (
                "Dates are beyond the 14-day forecast range, so these are historical climate averages for "
                f"{month_name} ({', '.join(str(y) for y in used_years)}), not a day-by-day forecast."
            ),
        }
        label = f"{tmin}–{tmax}°C" if tmin is not None and tmax is not None else f"high {tmax}°C"
        rain = f", rain on ~{int(rainy_share)}% of days" if rainy_share is not None else ""
        summary = f"Checked Open-Meteo: {geo['name']} {month_name} averages ({label}{rain})"
        return RawToolResult(data=data, summary=summary, llm_content=compact_json(data, ctx.settings.max_tool_outputs_chars))

    def summarize(self, args: dict[str, Any], data: Any) -> str:
        city = (data or {}).get("city") or args.get("city", "?")
        if (data or {}).get("mode") == "forecast":
            s = (data or {}).get("summary") or {}
            return f"Checked Open-Meteo: {city} forecast (avg high {s.get('avg_tmax_c')}°C, low {s.get('avg_tmin_c')}°C)"
        av = (data or {}).get("averages") or {}
        if av:
            return f"Checked Open-Meteo: {city} {data.get('month_name', '')} averages ({av.get('tmin_c')}–{av.get('tmax_c')}°C)"
        return f"Checked Open-Meteo: {city}"
