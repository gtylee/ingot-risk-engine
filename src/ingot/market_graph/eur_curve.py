"""Bounded EUR discount snapshot builder used by scenario sensitivity."""
from __future__ import annotations

import re
from datetime import date
from math import exp, isfinite
from typing import Any, Mapping, Protocol


class _BuildInputs(Protocol):
    asof: date
    inputs: Mapping[str, Any]


def build_eur_discount_snapshot(context: _BuildInputs) -> dict[str, Any]:
    """Build a bounded EUR continuous-zero curve snapshot from semantic factors.

    Inputs are ``eur_quotes`` (RiskFactorKey -> zero rate) and
    ``eur_convention`` (day_counter ``A365F`` or ``A360``). Only whole-year EUR discount
    pillars are supported. The result is data, never a live QuantLib handle.
    """
    from ingot.market_graph.cache import CacheInputError
    import QuantLib as ql
    from ingot.risk_factors import RiskFactorKey

    quotes = context.inputs["eur_quotes"]
    convention = context.inputs["eur_convention"]
    if not isinstance(quotes, Mapping) or not quotes or convention not in {"A365F", "A360"}:
        raise CacheInputError("EUR curve requires quotes and A365F or A360 convention")
    asof = ql.Date(context.asof.day, context.asof.month, context.asof.year)
    day_counter = ql.Actual365Fixed() if convention == "A365F" else ql.Actual360()
    knots: list[tuple[date, float]] = [(context.asof, 1.0)]
    seen: set[int] = set()
    for factor, raw_rate in quotes.items():
        if not isinstance(factor, RiskFactorKey) or factor.kind != "DISCOUNT_CURVE" or factor.qualifier != "EUR":
            raise CacheInputError("EUR curve quote requires a EUR discount RiskFactorKey")
        pillar = factor.coordinate_value("pillar")
        match = re.fullmatch(r"([1-9][0-9]*)Y", pillar or "")
        if factor.coordinate_type("pillar") != "text" or match is None:
            raise CacheInputError("EUR curve pillar must be a positive whole-year tenor")
        years = int(match.group(1))
        if years in seen:
            raise CacheInputError("duplicate EUR curve pillar")
        seen.add(years)
        rate = float(raw_rate)
        if not isfinite(rate):
            raise CacheInputError("EUR curve zero rates must be finite")
        maturity = ql.TARGET().advance(asof, ql.Period(years, ql.Years))
        maturity_date = date(maturity.year(), maturity.month(), maturity.dayOfMonth())
        discount = exp(-rate * day_counter.yearFraction(asof, maturity))
        if not isfinite(discount) or discount <= 0:
            raise CacheInputError("EUR curve discount factors must be finite and positive")
        knots.append((maturity_date, discount))
    knots.sort(key=lambda item: item[0])
    return {"asof": context.asof, "currency": "EUR", "day_counter": convention, "knots": tuple(knots)}


def runtime_eur_discount_curve(snapshot: Mapping[str, Any]) -> Any:
    """Construct a disposable QuantLib log-linear curve from immutable data."""
    from ingot.market_graph.cache import CacheInputError
    import QuantLib as ql

    if snapshot.get("currency") != "EUR" or snapshot.get("day_counter") not in {"A365F", "A360"}:
        raise CacheInputError("unsupported EUR curve snapshot")
    knots = tuple(snapshot["knots"])
    if len(knots) < 2 or knots[0] != (snapshot["asof"], 1.0):
        raise CacheInputError("EUR curve snapshot requires an as-of anchor and a pillar")
    dates = [ql.Date(day.day, day.month, day.year) for day, _ in knots]
    discounts = [float(discount) for _, discount in knots]
    day_counter = ql.Actual365Fixed() if snapshot["day_counter"] == "A365F" else ql.Actual360()
    return ql.DiscountCurve(dates, discounts, day_counter)
