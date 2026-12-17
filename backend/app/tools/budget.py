"""Tool 4: calculate_trip_budget - deterministic Decimal arithmetic.

The LLM never computes budget totals itself: this function is the single source of
truth and the verifier calls the same function to recompute the draft's budget.
"""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from app.schemas.profile import CURRENCY_SYMBOLS
from app.schemas.tools import BudgetArgs
from app.tools.base import BaseTool, RawToolResult, ToolContext, compact_json

ONE = Decimal("1")
ZERO = Decimal("0")
HUNDRED = Decimal("100")


def _d(value: Any) -> Decimal:
    return Decimal(str(value))


def _round(value: Decimal) -> Decimal:
    return value.quantize(ONE, rounding=ROUND_HALF_UP)


def format_money(amount: Any, currency: str = "INR") -> str:
    if amount is None:
        return "—"
    value = float(amount)
    text = f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"
    symbol = CURRENCY_SYMBOLS.get((currency or "INR").upper())
    return f"{symbol}{text}" if symbol else f"{currency} {text}"


def compute_budget(args: BudgetArgs) -> dict[str, Any]:
    """Pure function: exact Decimal arithmetic, each component rounded half-up to whole units."""
    transport_exact = _d(args.transport)
    stay_exact = _d(args.stay_per_night) * int(args.nights)
    food_exact = _d(args.food_per_day) * int(args.days)
    activities_exact = _d(args.activities)
    subtotal_exact = transport_exact + stay_exact + food_exact + activities_exact
    buffer_exact = subtotal_exact * _d(args.buffer_pct) / HUNDRED

    transport = _round(transport_exact)
    stay = _round(stay_exact)
    food = _round(food_exact)
    activities = _round(activities_exact)
    buffer_ = _round(buffer_exact)
    total = transport + stay + food + activities + buffer_
    per_day = _round(total / _d(args.days))

    limit = _round(_d(args.limit)) if args.limit is not None else None
    within_budget = bool(total <= limit) if limit is not None else None
    remaining = (limit - total) if limit is not None else None
    over_by = (total - limit) if limit is not None and total > limit else Decimal("0")

    def f(v: Decimal) -> float:
        return float(v)

    currency = args.currency.upper()
    return {
        "currency": currency,
        "currency_symbol": CURRENCY_SYMBOLS.get(currency, currency),
        "breakdown": {
            "transport": f(transport),
            "stay": f(stay),
            "food": f(food),
            "activities": f(activities),
            "buffer": f(buffer_),
            "total": f(total),
        },
        "total": f(total),
        "per_day": f(per_day),
        "limit": f(limit) if limit is not None else None,
        "within_budget": within_budget,
        "remaining": f(remaining) if remaining is not None else None,
        "over_by": f(over_by) if limit is not None else None,
        "inputs": {
            "transport": f(transport_exact),
            "stay_per_night": f(_d(args.stay_per_night)),
            "nights": int(args.nights),
            "food_per_day": f(_d(args.food_per_day)),
            "days": int(args.days),
            "activities": f(activities_exact),
            "buffer_pct": f(_d(args.buffer_pct)),
            "limit": f(limit) if limit is not None else None,
        },
        "formula": (
            "stay = stay_per_night × nights; food = food_per_day × days; "
            "buffer = buffer_pct% × (transport + stay + food + activities); "
            "total = transport + stay + food + activities + buffer (each component rounded half-up to whole units)"
        ),
        "computed_by": "deterministic-python-decimal",
    }


class BudgetTool(BaseTool):
    name = "calculate_trip_budget"
    label = "Budget"
    description = "Deterministic trip budget calculator. The LLM must use this tool for every total, and never do budget arithmetic itself."
    usage = (
        "transport = total round-trip transport cost; stay_per_night × nights; food_per_day × days; "
        "activities = total activities cost for the whole trip; buffer_pct (default 10); limit = total budget cap. "
        "Example: {\"currency\": \"INR\", \"transport\": 5600, \"stay_per_night\": 1900, \"nights\": 3, "
        "\"food_per_day\": 800, \"days\": 4, \"activities\": 700, \"buffer_pct\": 8, \"limit\": 18000}."
    )
    args_model = BudgetArgs
    fallback_note = "Budget calculator unavailable; budget not verified."

    async def _run(self, args: BudgetArgs, ctx: ToolContext) -> RawToolResult:
        data = compute_budget(args)
        cur = data["currency"]
        total = data["total"]
        summary = f"Budget calculated: {format_money(total, cur)}"
        if data["limit"] is not None:
            if data["within_budget"]:
                summary += f" (limit {format_money(data['limit'], cur)}, within budget)"
            else:
                summary += f" (limit {format_money(data['limit'], cur)}, OVER by {format_money(data['over_by'], cur)})"
        data["summary"] = summary
        return RawToolResult(data=data, summary=summary, llm_content=compact_json(data, ctx.settings.max_tool_outputs_chars))

    def summarize(self, args: dict[str, Any], data: Any) -> str:
        data = data or {}
        if data.get("summary"):
            return str(data["summary"])
        cur = data.get("currency") or args.get("currency", "INR")
        if data.get("total") is not None:
            text = f"Budget calculated: {format_money(data['total'], cur)}"
            if data.get("limit") is not None:
                text += " (within budget)" if data.get("within_budget") else " (OVER budget)"
            return text
        return "Budget calculated"
