"""Bounded IMM money-market futures projection bootstrap."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

import QuantLib as ql

from ingot.market_builders.ibor import SUPPORTED, _named_index
from ingot.market_graph import CacheInputError
from ingot.conventions.daycounts import day_counter


def _qdate(value: date) -> ql.Date:
    if type(value) is not date:
        raise CacheInputError("future expiry must be a calendar date")
    return ql.Date(value.day, value.month, value.year)


def _pdate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


@dataclass(frozen=True, slots=True)
class FutureQuote:
    quote_id: str
    index_name: str
    imm_date: date
    price: float  # Exchange price on the 100 minus percentage-rate scale.
    convexity_adjustment: float = 0.0  # Decimal rate, not price points.


def build_imm_future_snapshot(asof: date, quotes: tuple[FutureQuote, ...],
                              *, index_name: str, curve_day_count: str | None = None) -> dict:
    """Bootstrap one named IBOR projection curve from exact IMM futures.

    The independent contract check uses the index's value/maturity dates,
    day count and discount ratio, not the helper's impliedQuote alone.
    """
    if index_name not in SUPPORTED or type(asof) is not date or not quotes:
        raise CacheInputError("unsupported index, asof, or empty future strip")
    if curve_day_count is None:
        curve_day_count = "A365F" if index_name.startswith("GBP") else "A360"
    if curve_day_count not in {"A360", "A365F"}:
        raise CacheInputError("unsupported explicit futures curve day count")
    old = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = _qdate(asof)
    try:
        handle = ql.RelinkableYieldTermStructureHandle()
        index = _named_index(SUPPORTED[index_name], handle, ql)
        helpers = []
        seen_ids, seen_pillars = set(), set()
        for quote in quotes:
            if (not isinstance(quote, FutureQuote) or quote.index_name != index_name
                    or not quote.quote_id or quote.quote_id in seen_ids
                    or not isfinite(quote.price) or not 0 < quote.price < 100
                    or not isfinite(quote.convexity_adjustment)
                    or quote.imm_date < asof or not ql.IMM.isIMMdate(_qdate(quote.imm_date), False)):
                raise CacheInputError("unsupported, duplicate, or non-IMM future quote")
            helper = ql.FuturesRateHelper(quote.price, _qdate(quote.imm_date), index,
                                          quote.convexity_adjustment, ql.Futures.IMM)
            pillar = _pdate(helper.pillarDate())
            if pillar in seen_pillars:
                raise CacheInputError("duplicate futures pillar")
            seen_ids.add(quote.quote_id)
            seen_pillars.add(pillar)
            helpers.append((quote, helper))
        curve = ql.PiecewiseLogLinearDiscount(_qdate(asof), [h for _, h in helpers],
                                               day_counter(curve_day_count))
        curve.discount(curve.maxDate())
        handle.linkTo(curve)
        diagnostics = []
        for quote, helper in helpers:
            start = _qdate(quote.imm_date)
            end = index.maturityDate(start)
            accrual = index.dayCounter().yearFraction(start, end)
            rate = (curve.discount(start) / curve.discount(end) - 1) / accrual
            contract_price = 100 * (1 - rate - quote.convexity_adjustment)
            if abs(contract_price - quote.price) > 1e-10:
                raise CacheInputError("future contractual price residual exceeds 1e-10")
            diagnostics.append((quote.quote_id, _pdate(end), contract_price - quote.price))
        return {"asof": asof, "currency": SUPPORTED[index_name].currency,
                "index_name": index_name, "day_counter": curve_day_count,
                "knots": tuple((_pdate(d), float(curve.discount(d))) for d in curve.dates()),
                "diagnostics": tuple(diagnostics), "quote_scale": "price_points_100_minus_rate",
                "convexity_unit": "decimal_rate"}
    finally:
        ql.Settings.instance().evaluationDate = old


__all__ = ["FutureQuote", "build_imm_future_snapshot"]
